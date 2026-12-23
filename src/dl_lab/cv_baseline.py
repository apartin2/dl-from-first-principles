"""Classical OpenCV sub-pixel localizer adapted from cv-monocular-metrology for 64x64 crops."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional

import cv2
import numpy as np

from dl_lab.cv_data import CropSample, DEFAULT_ELEVATION_DEG, keypoints_to_height_in


@dataclass
class ClassicalPrediction:
    keypoints_xy: np.ndarray  # float32 (3, 2)
    height_in: float
    detected: bool
    latency_ms: float


def _fit_circle_kasa(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    """Algebraic least-squares circle fit (cx, cy, radius) for sub-pixel rim points."""
    a_mat = np.column_stack([2.0 * xs, 2.0 * ys, np.ones_like(xs)])
    b_vec = xs**2 + ys**2
    sol, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    cx, cy, c_val = float(sol[0]), float(sol[1]), float(sol[2])
    r = float(np.sqrt(max(1e-6, c_val + cx * cx + cy * cy)))
    return cx, cy, r


def _find_ball_candidate_crop(
    image_bgr: np.ndarray,
    min_diam_px: float = 10.0,
) -> Optional[tuple[int, int, int, int]]:
    """Coarse HSV white-ball detector tuned for 64x64 tee-box crops."""
    h_img, w_img = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array([0, 0, 128], dtype=np.uint8),
        np.array([180, 78, 255], dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_bbox: Optional[tuple[int, int, int, int]] = None
    best_score = -1.0
    min_area = np.pi * (min_diam_px / 2.0) ** 2 * 0.50

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim <= 1e-6:
            continue
        circ = float(4.0 * np.pi * area / (perim * perim))
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = min(w, h) / max(1.0, max(w, h))
        cx_norm = abs((x + w / 2.0) / float(w_img) - 0.5)
        cy_norm = abs((y + h / 2.0) / float(h_img) - 0.36)
        center_prior = float(np.exp(-2.2 * (cx_norm**2 + cy_norm**2)))
        score = area * (circ**2) * aspect * (0.35 + 0.65 * center_prior)
        if score > best_score:
            best_score = score
            best_bbox = (int(x), int(y), int(w), int(h))
    return best_bbox


def predict_classical_crop(
    image_bgr: np.ndarray,
    upscale: int = 4,
    elevation_deg: float = DEFAULT_ELEVATION_DEG,
) -> ClassicalPrediction:
    """
    Run the Stage 2 + Stage 3 OpenCV sub-pixel localizer on a single 64x64 crop.

    - Ball rim: 4x bicubic upsample + 72-ray white_score radial gradient + parabolic
      sub-pixel offset + MAD-filtered Kasa least-squares circle fit.
    - Tee base: smoothed R-G wood-vs-turf vertical profile below ball bottom with
      linear midpoint crossing.
    """
    t0 = time.perf_counter()
    h_img, w_img = image_bgr.shape[:2]
    bbox = _find_ball_candidate_crop(image_bgr, min_diam_px=10.0)
    detected = bbox is not None
    if bbox is None:
        # Fallback center seed so metrics reflect real failure magnitude without NaNs
        bbox = (w_img // 2 - 9, int(h_img * 0.20), 18, 18)

    bx, by, bw, bh = bbox
    est_d = float(max(bw, bh))
    roi_up = cv2.resize(
        image_bgr,
        (w_img * upscale, h_img * upscale),
        interpolation=cv2.INTER_CUBIC,
    )
    uh, uw = roi_up.shape[:2]
    u_float = float(upscale)

    c0_x = (bx + bw / 2.0) * u_float
    c0_y = (by + bh / 2.0) * u_float
    r0 = (est_d / 2.0) * u_float

    b_ch = roi_up[:, :, 0].astype(np.float32)
    g_ch = roi_up[:, :, 1].astype(np.float32)
    r_ch = roi_up[:, :, 2].astype(np.float32)
    lum = 0.114 * b_ch + 0.587 * g_ch + 0.299 * r_ch
    excess_g = g_ch - 0.5 * (r_ch + b_ch)
    white_score = lum - 1.2 * np.maximum(0.0, excess_g)

    edge_xs: list[float] = []
    edge_ys: list[float] = []
    r_min = max(2.0, r0 * 0.55)
    r_max = r0 * 1.42
    n_samples = max(28, int(round(r_max - r_min)) * 2)
    rs = np.linspace(r_min, r_max, n_samples)

    for deg in np.linspace(0.0, 360.0, 72, endpoint=False):
        if 55.0 <= deg <= 125.0:
            continue
        ang = np.deg2rad(deg)
        pxs = c0_x + rs * np.cos(ang)
        pys = c0_y + rs * np.sin(ang)
        if np.any(pxs < 1) or np.any(pxs >= uw - 2) or np.any(pys < 1) or np.any(pys >= uh - 2):
            continue
        ix = np.round(pxs).astype(np.int32)
        iy = np.round(pys).astype(np.int32)
        prof = white_score[iy, ix]
        grad = np.diff(prof)
        if len(grad) < 3:
            continue
        g_idx = int(np.argmin(grad))
        if grad[g_idx] >= -1.5:
            continue
        offset = 0.0
        if 0 < g_idx < len(grad) - 1:
            y_m, y_0, y_p = float(grad[g_idx - 1]), float(grad[g_idx]), float(grad[g_idx + 1])
            denom = y_m - 2.0 * y_0 + y_p
            if abs(denom) > 1e-6:
                offset = float(np.clip(0.5 * (y_m - y_p) / denom, -0.5, 0.5))
        r_edge = float(rs[g_idx] + (rs[1] - rs[0]) * (0.5 + offset))
        edge_xs.append(float(c0_x + r_edge * np.cos(ang)))
        edge_ys.append(float(c0_y + r_edge * np.sin(ang)))

    if len(edge_xs) >= 12:
        ex = np.asarray(edge_xs, dtype=np.float64)
        ey = np.asarray(edge_ys, dtype=np.float64)
        cx_u, cy_u, r_u = _fit_circle_kasa(ex, ey)
        dists = np.sqrt((ex - cx_u) ** 2 + (ey - cy_u) ** 2)
        resid = np.abs(dists - r_u)
        med_r = float(np.median(resid))
        inliers = resid <= max(1.5, 3.0 * 1.4826 * med_r)
        if int(np.sum(inliers)) >= 10:
            cx_u, cy_u, r_u = _fit_circle_kasa(ex[inliers], ey[inliers])
    else:
        cx_u, cy_u, r_u = c0_x, c0_y, r0
        detected = False

    ball_bottom_u = cy_u + r_u
    strip_half_w = max(2, int(round(r_u * 0.14)))
    sx0 = max(0, int(round(cx_u)) - strip_half_w)
    sx1 = min(uw, int(round(cx_u)) + strip_half_w + 1)
    y_start = max(0, int(round(ball_bottom_u + 0.08 * r_u)))
    y_end = min(uh - 1, int(round(ball_bottom_u + 3.4 * r_u)))

    if y_end - y_start < 4 or sx1 <= sx0:
        turf_u = ball_bottom_u
    else:
        warm_strip = (r_ch[y_start:y_end, sx0:sx1] - g_ch[y_start:y_end, sx0:sx1]).mean(axis=1)
        warm_smooth = np.convolve(warm_strip, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")
        w_max = float(np.max(warm_smooth[: max(3, len(warm_smooth) // 2)]))
        if len(warm_smooth) >= 12:
            w_min = float(np.median(warm_smooth[int(len(warm_smooth) * 0.78) :]))
        else:
            w_min = float(np.min(warm_smooth))
        raw_contrast = max(0.0, w_max - w_min)

        if raw_contrast < 10.0:
            turf_u = ball_bottom_u
        else:
            midpoint = 0.5 * (w_max + w_min)
            peak_idx = int(np.argmax(warm_smooth[: max(3, len(warm_smooth) // 2)]))
            cross_idx = None
            for idx in range(peak_idx, len(warm_smooth) - 1):
                if warm_smooth[idx] >= midpoint and warm_smooth[idx + 1] < midpoint:
                    cross_idx = idx
                    break
            if cross_idx is None:
                above = np.where(warm_smooth >= midpoint)[0]
                turf_u = float(y_start + (above[-1] if len(above) > 0 else 0))
            else:
                v0 = float(warm_smooth[cross_idx])
                v1 = float(warm_smooth[cross_idx + 1])
                frac = (v0 - midpoint) / max(1e-6, v0 - v1)
                turf_u = float(y_start + cross_idx + frac)

    ball_cx = cx_u / u_float
    ball_top_y = (cy_u - r_u) / u_float
    ball_bottom_y = (cy_u + r_u) / u_float
    turf_y = turf_u / u_float

    kps = np.array(
        [
            [ball_cx, ball_top_y],
            [ball_cx, ball_bottom_y],
            [ball_cx, turf_y],
        ],
        dtype=np.float32,
    )
    kps = np.clip(kps, 0.0, float(w_img - 1))
    height_in = keypoints_to_height_in(kps, elevation_deg=elevation_deg)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ClassicalPrediction(
        keypoints_xy=kps,
        height_in=height_in,
        detected=detected,
        latency_ms=elapsed_ms,
    )


def evaluate_classical_baseline(
    samples: list[CropSample],
    upscale: int = 4,
    elevation_deg: float = DEFAULT_ELEVATION_DEG,
) -> tuple[dict, list[ClassicalPrediction]]:
    """Evaluate the classical OpenCV localizer across a list of CropSample items."""
    preds = [
        predict_classical_crop(s.image_bgr, upscale=upscale, elevation_deg=elevation_deg)
        for s in samples
    ]
    kp_errs = np.stack(
        [np.linalg.norm(p.keypoints_xy - s.keypoints_xy, axis=1) for p, s in zip(preds, samples)],
        axis=0,
    )  # (N, 3)
    h_errs = np.array([abs(p.height_in - s.true_height_in) for p, s in zip(preds, samples)], dtype=np.float64)
    lat_ms = np.array([p.latency_ms for p in preds], dtype=np.float64)
    det_rate = float(np.mean([1.0 if p.detected else 0.0 for p in preds]))

    metrics = {
        "detection_rate": det_rate,
        "mean_kp_err_px": float(np.mean(kp_errs)),
        "median_kp_err_px": float(np.median(kp_errs)),
        "p95_kp_err_px": float(np.percentile(kp_errs, 95)),
        "per_kp_err_px": {
            "ball_top": float(np.mean(kp_errs[:, 0])),
            "ball_bottom": float(np.mean(kp_errs[:, 1])),
            "tee_base": float(np.mean(kp_errs[:, 2])),
        },
        "height_mae_in": float(np.mean(h_errs)),
        "height_p95_err_in": float(np.percentile(h_errs, 95)),
        "inference_ms_per_crop": float(np.mean(lat_ms)),
    }
    return metrics, preds
