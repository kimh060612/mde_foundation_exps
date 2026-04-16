from __future__ import absolute_import, division, print_function

import os
import sys

# 이 파일이 있는 디렉터리를 import path에 추가
here = os.path.dirname(os.path.abspath(__file__))
if here not in sys.path:
    sys.path.insert(0, here)


import numpy as np
import cv2


def _to_gray_float(image: np.ndarray) -> np.ndarray:
    """Convert image to grayscale float32 in [0, 1]."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray = gray.astype(np.float32)

    # normalize if needed
    if gray.max() > 1.0:
        gray /= 255.0

    return gray


def directional_gradient_score(image: np.ndarray, eps: float = 1e-8) -> float:
    """
    Directional-gradient-based motion blur score.
    Returns a scalar where a larger motion blur generally leads to a smaller value.

    Idea:
    - Compute Sobel gradients gx, gy
    - Measure total gradient energy
    - Penalize anisotropy between x/y gradient energies
    - Strong motion blur often causes directional imbalance and reduced sharpness

    Returns:
        score (float): larger is sharper / less motion-blurred
    """
    gray = _to_gray_float(image)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    ex = float(np.mean(gx ** 2))
    ey = float(np.mean(gy ** 2))

    total_energy = ex + ey
    anisotropy = abs(ex - ey) / (total_energy + eps)

    # high total gradient energy is good
    # large anisotropy is suspicious for directional motion blur
    score = total_energy * (1.0 - anisotropy)

    return float(score)


def fft_motion_blur_score(
    image: np.ndarray,
    r_min_ratio: float = 0.15,
    r_max_ratio: float = 0.45,
    num_angles: int = 180,
    eps: float = 1e-8,
) -> float:
    """
    FFT-based motion blur score.
    Returns a scalar where a larger motion blur generally leads to a smaller value.

    Idea:
    - Compute FFT magnitude spectrum
    - Focus on mid/high-frequency annulus
    - Aggregate energy by angle
    - Motion blur tends to:
        (1) reduce high-frequency energy
        (2) create stronger directional anisotropy
    - Final score = high-frequency energy / directional anisotropy penalty

    Args:
        image: input image, grayscale or BGR
        r_min_ratio: inner radius ratio for annulus
        r_max_ratio: outer radius ratio for annulus
        num_angles: number of angular bins

    Returns:
        score (float): larger is sharper / less motion-blurred
    """
    gray = _to_gray_float(image)
    h, w = gray.shape

    # Windowing to reduce FFT boundary artifacts
    win_y = np.hanning(h)
    win_x = np.hanning(w)
    window = np.outer(win_y, win_x)
    gray_win = gray * window

    # FFT magnitude
    fft = np.fft.fftshift(np.fft.fft2(gray_win))
    mag = np.abs(fft)

    cy, cx = h // 2, w // 2
    yy, xx = np.indices((h, w))
    x = xx - cx
    y = yy - cy

    r = np.sqrt(x**2 + y**2)
    theta = (np.arctan2(y, x) + np.pi) % np.pi   # [0, pi), orientation only

    r_max = min(h, w) / 2.0
    r_min_thr = r_min_ratio * r_max
    r_max_thr = r_max_ratio * r_max

    # annulus mask for mid/high frequencies
    mask = (r >= r_min_thr) & (r <= r_max_thr)

    if not np.any(mask):
        return 0.0

    # angular aggregation
    angle_bins = np.linspace(0, np.pi, num_angles + 1)
    angular_energy = np.zeros(num_angles, dtype=np.float64)

    theta_m = theta[mask]
    mag_m = mag[mask]

    bin_idx = np.digitize(theta_m, angle_bins) - 1
    bin_idx = np.clip(bin_idx, 0, num_angles - 1)

    for i in range(num_angles):
        vals = mag_m[bin_idx == i]
        if len(vals) > 0:
            angular_energy[i] = vals.mean()

    mean_energy = float(np.mean(angular_energy))
    std_energy = float(np.std(angular_energy))

    # coefficient of variation: larger -> more directional anisotropy
    anisotropy = std_energy / (mean_energy + eps)

    # final score: high-frequency energy kept, but penalize strong directionality
    score = mean_energy / (1.0 + anisotropy)

    return float(score)


def motion_blur_score(
    image: np.ndarray,
    alpha: float = 0.5,
    beta: float = 0.5,
    eps: float = 1e-12,
) -> float:
    """
    Combined motion blur score from:
    - directional gradient score
    - FFT-based motion blur score

    Returns one scalar value.
    Larger motion blur -> smaller score (heuristically).

    Args:
        image: input image
        alpha: weight for directional gradient score
        beta: weight for FFT score

    Returns:
        score (float)
    """
    g_score = directional_gradient_score(image)
    f_score = fft_motion_blur_score(image)

    # geometric-style fusion for robustness
    score = (max(g_score, eps) ** alpha) * (max(f_score, eps) ** beta)
    return float(score) # 