"""Self-contained 64x64 synthetic tee-box metrology crop simulator & PyTorch Dataset."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

GOLF_BALL_DIAMETER_IN: float = 1.680
DEFAULT_ELEVATION_DEG: float = 12.0
CROP_SIZE: int = 64

KEYPOINT_NAMES: tuple[str, str, str] = ("ball_top", "ball_bottom", "tee_base")

ShiftMode = Literal["in_dist", "ood_shift"]
RegimeMode = Literal["clean", "hard"]


@dataclass
class CropSample:
    """Single 64x64 tee-box crop with exact sub-pixel ground-truth keypoints."""

    image_bgr: np.ndarray  # uint8 (64, 64, 3)
    keypoints_xy: np.ndarray  # float32 (3, 2): [ball_top, ball_bottom, tee_base]
    true_height_in: float
    ball_diam_px: float
    regime: str
    tee_style: str


def keypoints_to_height_in(
    keypoints_xy: np.ndarray,
    elevation_deg: float = DEFAULT_ELEVATION_DEG,
) -> float:
    """
    Convert 3 sub-pixel keypoints [ball_top, ball_bottom, tee_base] into physical height (in).

    Uses the known-reference pinhole identity:
        h = D_ball * (exposed_px / ball_diam_px) / cos(theta)
    """
    kps = np.asarray(keypoints_xy, dtype=np.float64)
    ball_diam_px = max(2.0, float(np.linalg.norm(kps[1] - kps[0])))
    exposed_px = max(0.0, float(kps[2, 1] - kps[1, 1]))
    cos_t = math.cos(math.radians(elevation_deg))
    return float(GOLF_BALL_DIAMETER_IN * (exposed_px / ball_diam_px) / cos_t)


def _apply_jpeg_roundtrip(img_bgr: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return img_bgr
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return decoded if decoded is not None else img_bgr


def _make_turf_patch(size: int, rng: np.random.Generator, hard: bool) -> np.ndarray:
    yy, _ = np.mgrid[0:size, 0:size].astype(np.float32)
    grad = 0.72 + 0.34 * (yy / float(size))
    hue_var = float(rng.uniform(-12.0, 12.0)) if hard else float(rng.uniform(-5.0, 5.0))
    base_b = (42.0 + 0.5 * hue_var) * grad
    base_g = (110.0 + hue_var) * grad
    base_r = (54.0 + 0.7 * hue_var) * grad

    coarse_sz = max(4, size // 8 + 1)
    coarse = rng.normal(0.0, 13.0 if hard else 10.0, size=(coarse_sz, coarse_sz)).astype(np.float32)
    coarse_up = cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)
    fine = rng.normal(0.0, 10.0 if hard else 7.5, size=(size, size)).astype(np.float32)
    fine_v = cv2.GaussianBlur(fine, (3, 5), 0.85)

    img = np.stack(
        [
            base_b + 0.55 * coarse_up + 0.5 * fine_v,
            base_g + 1.00 * coarse_up + 1.0 * fine_v,
            base_r + 0.65 * coarse_up + 0.6 * fine_v,
        ],
        axis=-1,
    )
    return np.clip(img, 0.0, 255.0).astype(np.float32)


def _sample_tee_color_bgr(
    regime: RegimeMode,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """Return base tee BGR color and style label."""
    if regime == "clean":
        shift = float(rng.uniform(-10.0, 10.0))
        bgr = np.array([92.0 + 0.4 * shift, 162.0 + 0.3 * shift, 218.0 + 0.2 * shift], dtype=np.float32)
        return np.clip(bgr, 40.0, 250.0), "natural_wood"

    # Hard regime: 55% painted/plastic tees where classical R-G contrast disappears or flips!
    p = float(rng.random())
    if p < 0.45:
        shift = float(rng.uniform(-16.0, 16.0))
        bgr = np.array([90.0 + 0.5 * shift, 160.0 + 0.4 * shift, 216.0 + 0.3 * shift], dtype=np.float32)
        return np.clip(bgr, 38.0, 250.0), "natural_wood"
    if p < 0.60:
        v = float(rng.uniform(210.0, 238.0))
        return np.array([v, v, v], dtype=np.float32), "white_plastic"
    if p < 0.74:
        v = float(rng.uniform(158.0, 188.0))
        return np.array([v + 4.0, v + 2.0, v - 2.0], dtype=np.float32), "light_gray"
    if p < 0.88:
        return np.array([218.0, 178.0, 108.0], dtype=np.float32), "sky_blue"
    return np.array([112.0, 216.0, 218.0], dtype=np.float32), "pale_yellow"


def _render_crop(
    regime: RegimeMode,
    shift_mode: ShiftMode,
    elevation_deg: float,
    rng: np.random.Generator,
) -> CropSample:
    hard = regime == "hard"
    size = CROP_SIZE
    cos_t = math.cos(math.radians(elevation_deg))

    # Guarantee ball_diam_px + exposed_px <= ~50 px so all 3 keypoints fit safely in [5, 58]
    ball_diam_px = float(rng.uniform(15.0, 22.0))
    ball_r = ball_diam_px / 2.0
    true_height_in = float(rng.uniform(0.75, 2.15))
    exposed_px = true_height_in * (ball_diam_px / GOLF_BALL_DIAMETER_IN) * cos_t

    cy_min = 5.0 + ball_r
    cy_max = (size - 6.0) - ball_r - exposed_px
    if cy_max < cy_min:
        ball_cy = 0.5 * (cy_min + cy_max)
    else:
        ball_cy = float(rng.uniform(cy_min, cy_max))

    if shift_mode == "in_dist":
        ball_cx = float(rng.uniform(26.0, 38.0))
    else:
        if float(rng.random()) < 0.5:
            ball_cx = float(rng.uniform(18.0, 23.0))
        else:
            ball_cx = float(rng.uniform(41.0, 46.0))

    ball_top_y = ball_cy - ball_r
    ball_bottom_y = ball_cy + ball_r
    visible_turf_y = ball_bottom_y + exposed_px

    canvas = _make_turf_patch(size, rng, hard=hard)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    # Slight foreground turf tint below contact line
    fg_alpha = np.clip((yy - (visible_turf_y - 1.5)) / 4.0, 0.0, 1.0)[..., None]
    fg_tint = np.array([36.0, 98.0, 46.0], dtype=np.float32)
    canvas = canvas * (1.0 - 0.35 * fg_alpha) + fg_tint * (0.35 * fg_alpha)

    # Occasional bright background distractor near crop corner in hard mode
    if hard and float(rng.random()) < 0.35:
        side_x = float(rng.choice([rng.uniform(4.0, 10.0), rng.uniform(54.0, 60.0)]))
        side_y = float(rng.choice([rng.uniform(5.0, 14.0), rng.uniform(48.0, 58.0)]))
        dr = float(rng.uniform(2.5, 4.5))
        d_mask = np.clip(0.5 - (np.sqrt((xx - side_x) ** 2 + (yy - side_y) ** 2) - dr), 0.0, 1.0)
        d_col = np.array([220.0, 224.0, 226.0], dtype=np.float32)
        canvas = canvas * (1.0 - d_mask[..., None]) + d_col * d_mask[..., None]

    # 1. Soft contact shadow just below tee base
    sh_dx = (xx - ball_cx) / max(1.0, ball_r * 1.15)
    sh_dy = (yy - (visible_turf_y + 1.5)) / max(1.0, ball_r * 0.25)
    sh_mask = np.exp(-1.8 * (sh_dx**2 + sh_dy**2))
    canvas *= 1.0 - (0.28 if hard else 0.16) * sh_mask[..., None]

    # 2. Tee peg with sub-pixel SDF horizontal edges & cylinder shading
    tee_base_bgr, tee_style = _sample_tee_color_bgr(regime, rng)
    tee_half_w = max(1.25, ball_r * 0.18)
    tee_top = ball_bottom_y - 1.0
    tee_bot = visible_turf_y
    x_alpha = np.clip(0.5 - (np.abs(xx - ball_cx) - tee_half_w), 0.0, 1.0)
    y_top_alpha = np.clip(yy - (tee_top - 0.5), 0.0, 1.0)
    y_bot_alpha = np.clip((tee_bot + 0.5) - yy, 0.0, 1.0)
    tee_alpha = x_alpha * y_top_alpha * y_bot_alpha

    u_tee = np.clip((xx - ball_cx) / max(1e-3, tee_half_w), -1.0, 1.0)
    cyl_shade = 0.78 + 0.26 * np.sqrt(np.clip(1.0 - u_tee**2, 0.0, 1.0))
    cup_dist = np.clip((yy - (ball_bottom_y - 0.8)) / max(1.5, ball_r * 0.25), 0.0, 1.0)
    cyl_shade *= 0.84 + 0.16 * cup_dist
    tee_bgr = np.clip(tee_base_bgr[None, None, :] * cyl_shade[..., None], 20.0, 252.0)
    canvas = canvas * (1.0 - tee_alpha[..., None]) + tee_bgr * tee_alpha[..., None]

    # 3. Mild foreground grass wisps near contact line in hard mode (keeps true visible_turf_y legible)
    if hard and float(rng.random()) < 0.65:
        phase = float(rng.uniform(0.0, 6.28))
        wisp_top = visible_turf_y - float(rng.uniform(0.3, 1.3)) + 0.65 * np.sin(xx * 0.9 + phase)
        corridor = np.clip(1.0 - np.abs(xx - ball_cx) / max(3.5, ball_r * 1.6), 0.0, 1.0)
        wisp_alpha = (
            np.clip(yy - (wisp_top - 0.4), 0.0, 1.0)
            * np.clip((visible_turf_y + 1.8) - yy, 0.0, 1.0)
            * (corridor > 0.0).astype(np.float32)
            * float(rng.uniform(0.35, 0.72))
        )
        wisp_col = np.array([32.0, 102.0, 42.0], dtype=np.float32)
        canvas = canvas * (1.0 - wisp_alpha[..., None]) + wisp_col * wisp_alpha[..., None]

    # 4. Golf ball (exact sub-pixel SDF sphere with Lambertian shading)
    dist = np.sqrt((xx - ball_cx) ** 2 + (yy - ball_cy) ** 2)
    ball_alpha = np.clip(0.5 - (dist - ball_r), 0.0, 1.0)
    nx = np.clip((xx - ball_cx) / max(1e-3, ball_r), -1.0, 1.0)
    ny = np.clip((yy - ball_cy) / max(1e-3, ball_r), -1.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - nx**2 - ny**2, 0.0, 1.0))

    if hard:
        lx = float(rng.uniform(-0.65, 0.65))
        ly = float(rng.uniform(-0.65, -0.10))
        lz = float(np.sqrt(max(0.1, 1.0 - lx**2 - ly**2)))
        lambert = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
        limb_dark = 148.0 + float(rng.uniform(-16.0, 24.0))
        cast_dark = np.clip(ny * 0.55, 0.0, 1.0) * float(rng.uniform(12.0, 38.0))
        intensity = limb_dark + 88.0 * lambert - cast_dark
    else:
        lx = float(rng.uniform(-0.42, 0.42))
        ly = float(rng.uniform(-0.55, -0.25))
        lz = float(np.sqrt(max(0.1, 1.0 - lx**2 - ly**2)))
        lambert = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
        intensity = 180.0 + 68.0 * lambert

    dimple = 2.5 * np.sin(xx * 1.45) * np.sin(yy * 1.45)
    ball_gray = np.clip(intensity + dimple, 128.0, 253.0)
    ball_bgr = np.stack([ball_gray * 0.99, ball_gray, ball_gray], axis=-1)
    canvas = canvas * (1.0 - ball_alpha[..., None]) + ball_bgr * ball_alpha[..., None]

    # 5. Harsh diagonal/bottom cast shadow & optional grazing side rim shadow in hard mode
    if hard:
        shade_strength = float(rng.uniform(0.20, 0.42))
        angle = float(rng.uniform(-0.5, 0.5))
        split_y = ball_cy + float(rng.uniform(0.0, ball_r * 0.65))
        proj = (yy - split_y) + angle * (xx - ball_cx)
        cast_mask = np.clip(proj / 4.5, 0.0, 1.0)
        canvas *= 1.0 - shade_strength * cast_mask[..., None]

        if float(rng.random()) < 0.40:
            side = -1.0 if float(rng.random()) < 0.5 else 1.0
            rim_x = ball_cx + side * ball_r * float(rng.uniform(0.72, 0.95))
            rim_w = ball_r * float(rng.uniform(0.22, 0.36))
            rim_mask = (
                np.exp(-0.5 * ((xx - rim_x) / max(1.0, rim_w)) ** 2)
                * np.clip((yy - (ball_top_y - 1.0)) / 3.0, 0.0, 1.0)
                * np.clip((visible_turf_y + 3.0 - yy) / 3.0, 0.0, 1.0)
            )
            canvas *= 1.0 - float(rng.uniform(0.28, 0.46)) * rim_mask[..., None]

    # 6. Sensor noise
    noise_std = float(rng.uniform(3.5, 6.5)) if hard else 2.5
    canvas += rng.normal(0.0, noise_std, size=canvas.shape).astype(np.float32)
    img = np.clip(canvas, 0.0, 255.0).astype(np.uint8)

    # 7. Blur / optical softening
    if hard:
        if float(rng.random()) < 0.45:
            k = int(rng.choice([3, 5]))
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / k
            img = cv2.filter2D(img, -1, kernel)
        else:
            img = cv2.GaussianBlur(img, (5, 5), float(rng.uniform(0.80, 1.45)))
    else:
        img = cv2.GaussianBlur(img, (3, 3), float(rng.uniform(0.35, 0.75)))

    # 8. Broadcast JPEG compression round-trip
    q = int(rng.integers(48, 79)) if hard else int(rng.integers(68, 93))
    img = _apply_jpeg_roundtrip(img, quality=q)

    keypoints_xy = np.array(
        [
            [ball_cx, ball_top_y],
            [ball_cx, ball_bottom_y],
            [ball_cx, visible_turf_y],
        ],
        dtype=np.float32,
    )
    exact_height = keypoints_to_height_in(keypoints_xy, elevation_deg=elevation_deg)
    return CropSample(
        image_bgr=img,
        keypoints_xy=keypoints_xy,
        true_height_in=exact_height,
        ball_diam_px=ball_diam_px,
        regime=regime,
        tee_style=tee_style,
    )


def generate_crop_dataset(
    n_samples: int,
    clean_frac: float = 0.5,
    shift_mode: ShiftMode = "in_dist",
    elevation_deg: float = DEFAULT_ELEVATION_DEG,
    seed: int = 42,
) -> list[CropSample]:
    """Generate a deterministic list of synthetic 64x64 metrology crops."""
    rng = np.random.default_rng(seed)
    n_clean = int(round(n_samples * clean_frac))
    regimes: list[RegimeMode] = ["clean"] * n_clean + ["hard"] * max(0, n_samples - n_clean)
    rng.shuffle(regimes)
    return [
        _render_crop(regime=reg, shift_mode=shift_mode, elevation_deg=elevation_deg, rng=rng)
        for reg in regimes
    ]


class KeypointCropDataset(Dataset):
    """
    In-memory PyTorch Dataset returning (image_rgb_norm, keypoints_xy, true_height_in).

    Pixels are normalized to [-1, 1] as float32 (3, 64, 64) for fast CPU epochs.
    Optional horizontal flip mirrors x -> (W - 1) - x across all 3 keypoints.
    """

    def __init__(
        self,
        samples: list[CropSample],
        augment_hflip: bool = False,
        seed: int = 0,
    ) -> None:
        self.samples = samples
        self.augment_hflip = augment_hflip
        self._rng = np.random.default_rng(seed)

        imgs = []
        kps = []
        heights = []
        for s in samples:
            rgb = cv2.cvtColor(s.image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rgb = (rgb - 0.5) / 0.5
            imgs.append(np.transpose(rgb, (2, 0, 1)))
            kps.append(s.keypoints_xy.copy())
            heights.append(float(s.true_height_in))

        self.images = torch.from_numpy(np.stack(imgs, axis=0))
        self.keypoints = torch.from_numpy(np.stack(kps, axis=0))
        self.heights = torch.tensor(heights, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        kp = self.keypoints[idx]
        h = self.heights[idx]
        if self.augment_hflip and float(self._rng.random()) < 0.5:
            img = torch.flip(img, dims=[-1]).contiguous()
            kp = kp.clone()
            kp[:, 0] = float(img.shape[-1] - 1) - kp[:, 0]
        return img, kp, h
