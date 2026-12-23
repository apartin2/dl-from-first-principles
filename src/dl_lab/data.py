"""Leak-free UCI Adult (OpenML) data loading, preprocessing, and PyTorch Dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset

ADULT_NUM_COLS: list[str] = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]

ADULT_SKEW_COLS: list[str] = ["capital-gain", "capital-loss"]

ADULT_CAT_COLS: list[str] = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


@dataclass
class TabularSplit:
    """Aligned PyTorch tensors and raw pandas features for one split."""

    x_num: torch.Tensor      # float32 [N, D_num]
    x_cat: torch.Tensor      # int64   [N, D_cat] (0 reserved for <UNK>)
    y: torch.Tensor          # float32 [N]
    raw_df: pd.DataFrame     # unscaled copy for LightGBM / LogReg apples-to-apples
    y_np: np.ndarray         # int64   [N]


@dataclass
class TabularDataBundle:
    """Complete leak-free train / val / test bundle."""

    num_cols: list[str]
    cat_cols: list[str]
    cat_cardinalities: list[int]  # includes <UNK> token at index 0
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    train: TabularSplit
    val: TabularSplit
    test: TabularSplit


class TabularDataset(Dataset):
    """Minimal PyTorch Dataset yielding (x_num, x_cat, y) tuples."""

    def __init__(self, split: TabularSplit) -> None:
        self.x_num = split.x_num
        self.x_cat = split.x_cat
        self.y = split.y

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x_num[idx], self.x_cat[idx], self.y[idx]


def _preprocess_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    skew_cols: list[str],
) -> TabularDataBundle:
    """
    Fit numerical scalers and categorical vocabularies STRICTLY on train_df.

    Unseen categories in val/test map cleanly to index 0 (<UNK>), preventing
    test-set cardinality leakage.
    """
    def _prep_num(frame: pd.DataFrame) -> np.ndarray:
        arr = frame[num_cols].copy()
        for col in skew_cols:
            if col in arr.columns:
                arr[col] = np.log1p(np.maximum(0.0, arr[col].to_numpy(dtype=np.float64)))
        return arr.to_numpy(dtype=np.float64)

    scaler = StandardScaler()
    x_num_tr = scaler.fit_transform(_prep_num(train_df)).astype(np.float32)
    x_num_va = scaler.transform(_prep_num(val_df)).astype(np.float32)
    x_num_te = scaler.transform(_prep_num(test_df)).astype(np.float32)

    cat_vocabs: dict[str, dict[str, int]] = {}
    cardinalities: list[int] = []
    for col in cat_cols:
        uniques = sorted(train_df[col].fillna("__MISSING__").astype(str).unique().tolist())
        # Reserve 0 for unseen / <UNK> tokens at inference time
        vocab = {val: idx + 1 for idx, val in enumerate(uniques)}
        cat_vocabs[col] = vocab
        cardinalities.append(len(uniques) + 1)

    def _encode_cat(frame: pd.DataFrame) -> np.ndarray:
        cols_encoded = []
        for col in cat_cols:
            vocab = cat_vocabs[col]
            s = frame[col].fillna("__MISSING__").astype(str)
            cols_encoded.append(s.map(lambda v: vocab.get(v, 0)).to_numpy(dtype=np.int64))
        return np.column_stack(cols_encoded) if cols_encoded else np.empty((len(frame), 0), dtype=np.int64)

    x_cat_tr = _encode_cat(train_df)
    x_cat_va = _encode_cat(val_df)
    x_cat_te = _encode_cat(test_df)

    def _make_split(xn: np.ndarray, xc: np.ndarray, y: np.ndarray, raw: pd.DataFrame) -> TabularSplit:
        y_i64 = np.asarray(y, dtype=np.int64)
        return TabularSplit(
            x_num=torch.from_numpy(xn),
            x_cat=torch.from_numpy(xc),
            y=torch.from_numpy(y_i64.astype(np.float32)),
            raw_df=raw.reset_index(drop=True),
            y_np=y_i64,
        )

    return TabularDataBundle(
        num_cols=list(num_cols),
        cat_cols=list(cat_cols),
        cat_cardinalities=cardinalities,
        scaler_mean=scaler.mean_.astype(np.float64),
        scaler_scale=scaler.scale_.astype(np.float64),
        train=_make_split(x_num_tr, x_cat_tr, y_train, train_df[num_cols + cat_cols]),
        val=_make_split(x_num_va, x_cat_va, y_val, val_df[num_cols + cat_cols]),
        test=_make_split(x_num_te, x_cat_te, y_test, test_df[num_cols + cat_cols]),
    )


def load_adult_bundle(cache_dir: Path | str = "data", seed: int = 42) -> TabularDataBundle:
    """Download/cache UCI Adult (OpenML v2, 48,842 rows) and build stratified 70/15/15 splits."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    csv_path = cdir / "adult_openml.csv"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        raw = fetch_openml("adult", version=2, as_frame=True, parser="auto")
        df = raw.frame.copy()
        df.to_csv(csv_path, index=False)

    # Clean missing values consistently without peeking at distributions
    for col in ADULT_NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    for col in ADULT_CAT_COLS:
        df[col] = df[col].astype(str).str.strip().replace({"?": "__MISSING__", "nan": "__MISSING__"})

    y_all = (df["class"].astype(str).str.strip().str.startswith(">50K")).astype(np.int64).to_numpy()

    idx_all = np.arange(len(df))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx_all, y_all, test_size=0.30, stratify=y_all, random_state=seed
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    return _preprocess_split(
        df.iloc[idx_train], df.iloc[idx_val], df.iloc[idx_test],
        y_train, y_val, y_test,
        ADULT_NUM_COLS, ADULT_CAT_COLS, ADULT_SKEW_COLS,
    )


def make_synthetic_tabular_bundle(n_rows: int = 1200, seed: int = 42) -> TabularDataBundle:
    """Fast offline mixed-type tabular dataset strictly for unit tests and CI."""
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 1.0, size=n_rows)
    x1 = rng.normal(0.0, 1.0, size=n_rows)
    x2 = rng.normal(0.0, 1.0, size=n_rows)
    x3 = rng.normal(0.0, 1.0, size=n_rows)
    cat_a = rng.choice(["alpha", "beta", "gamma", "delta"], size=n_rows)
    cat_b = rng.choice(["north", "south", "east", "west", "central"], size=n_rows)

    cat_effect = np.where(cat_a == "alpha", 0.9, np.where(cat_a == "beta", -0.8, 0.1))
    cat_effect += np.where(cat_b == "north", 0.5, -0.2)
    logit = 1.1 * x0 - 0.9 * x1 + 0.65 * (x0 * x2) + 0.45 * np.tanh(x3) + cat_effect
    prob = 1.0 / (1.0 + np.exp(-logit))
    y_all = rng.binomial(1, prob).astype(np.int64)

    df = pd.DataFrame(
        {"x0": x0, "x1": x1, "x2": x2, "x3": x3, "cat_a": cat_a, "cat_b": cat_b}
    )
    # Inject one unseen category in test split to verify <UNK> mapping
    idx_all = np.arange(n_rows)
    idx_tr, idx_tmp, y_tr, y_tmp = train_test_split(idx_all, y_all, test_size=0.30, stratify=y_all, random_state=seed)
    idx_va, idx_te, y_va, y_te = train_test_split(idx_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)

    test_df = df.iloc[idx_te].copy()
    test_df.iloc[0, test_df.columns.get_loc("cat_a")] = "brand_new_unseen"

    return _preprocess_split(
        df.iloc[idx_tr], df.iloc[idx_va], test_df,
        y_tr, y_va, y_te,
        ["x0", "x1", "x2", "x3"], ["cat_a", "cat_b"], [],
    )
