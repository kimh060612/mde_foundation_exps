import cv2
import numpy as np
from eval_utils.motion_blur import motion_blur_score
from eval_utils.image_score import compute_composite_image_quality
from PIL import Image

DEPTH_AUG_FUNCS = [
    [
        Image.FLIP_LEFT_RIGHT
    ],
    [
        Image.FLIP_TOP_BOTTOM
    ],
    [
        Image.FLIP_TOP_BOTTOM, 
        Image.FLIP_LEFT_RIGHT
    ],
]

def _to_hwc(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
        image = np.transpose(image, (1, 2, 0))
    return image

def _to_gray_float(image: np.ndarray) -> np.ndarray:
    image = _to_hwc(image).astype(np.float32)
    if image.ndim == 2:
        gray = image
    else:
        if image.shape[-1] == 4:
            image = image[..., :3]
        if image.max() > 1.0:
            image = image / 255.0
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if gray.max() > 1.0:
        gray = gray / 255.0
    return gray

def _bounded_score(value: float, scale: float) -> float:
    value = max(float(value), 0.0)
    scale = max(float(scale), 1e-6)
    return value / (value + scale)


def _min_max_normalize(image: np.ndarray) -> np.ndarray:
    valid = np.isfinite(image)
    if not np.any(valid):
        return np.zeros_like(image, dtype=np.float32)

    value_min = float(np.percentile(image[valid], 2.0))
    value_max = float(np.percentile(image[valid], 98.0))
    if value_max - value_min < 1e-6:
        value_min = float(np.min(image[valid]))
        value_max = float(np.max(image[valid]))

    normalized = (image - value_min) / (value_max - value_min + 1e-6)
    normalized = np.clip(normalized, 0.0, 1.0)
    normalized[~valid] = 0.0
    return normalized.astype(np.float32)

def _normalize_float_map(image: np.ndarray) -> np.ndarray:
    image = _to_hwc(image).astype(np.float32)
    if image.ndim == 3:
        if image.shape[-1] == 1:
            image = image[..., 0]
        else:
            image = np.mean(image, axis=-1)
    image = np.squeeze(image)
    if image.ndim != 2:
        raise ValueError(f"Expected a single-channel map, got shape {image.shape}")

    valid = np.isfinite(image)
    if not np.any(valid):
        return np.zeros_like(image, dtype=np.float32)

    value_min = float(np.percentile(image[valid], 2.0))
    value_max = float(np.percentile(image[valid], 98.0))
    if value_max - value_min < 1e-6:
        value_min = float(np.min(image[valid]))
        value_max = float(np.max(image[valid]))

    normalized = (image - value_min) / (value_max - value_min + 1e-6)
    normalized = np.clip(normalized, 0.0, 1.0)
    normalized[~valid] = 0.0
    return normalized.astype(np.float32)


def _resize_to_match(image: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    if image.shape != target_shape:
        image = cv2.resize(image, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
    return image


def _gradient_magnitude(image: np.ndarray, blur_ksize: int = 5) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    if blur_ksize > 1:
        image = cv2.GaussianBlur(image, (blur_ksize, blur_ksize), 0)

    grad_x = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)

    valid = np.isfinite(grad_mag)
    if not np.any(valid):
        return np.zeros_like(image, dtype=np.float32)

    scale = float(np.percentile(grad_mag[valid], 95.0))
    if scale < 1e-6:
        scale = float(np.max(grad_mag[valid]))
    if scale < 1e-6:
        return np.zeros_like(image, dtype=np.float32)

    return np.clip(grad_mag / (scale + 1e-6), 0.0, 1.0)


def _edge_mask(edge_strength: np.ndarray, percentile: float = 75.0, min_threshold: float = 0.1) -> tuple[np.ndarray, float]:
    values = edge_strength[np.isfinite(edge_strength)]
    values = values[values > 0.0]
    if values.size == 0:
        return np.zeros_like(edge_strength, dtype=bool), float(min_threshold)

    threshold = float(np.percentile(values, percentile))
    threshold = max(threshold, float(min_threshold))
    return edge_strength >= threshold, threshold


def image_sharpness_reward(rgb: np.ndarray) -> dict:
    gray = _to_gray_float(rgb)

    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(grad_x * grad_x + grad_y * grad_y))

    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    lap_var = float(np.var(laplacian))

    # Motion blur로 edge energy가 줄어드는 방향을 positive reward로 변환한다.
    tenengrad_score = _bounded_score(tenengrad, scale=0.01)
    laplacian_score = _bounded_score(lap_var, scale=0.001)
    reward = 0.7 * tenengrad_score + 0.3 * laplacian_score
    
    return {
        "reward": float(reward),
        "tenengrad": tenengrad,
        "laplacian_var": lap_var,
    }

def reward_flipped_img(
    original_rgb,
    depth_original,
    depth_flipped,
    image_weight: float = 0.1,
    depth_weight: float = 0.9,
):
    sharp_original = motion_blur_score(original_rgb) # _bounded_score( , scale=0.01)
    depth_flipped = Image.fromarray(depth_flipped).transpose(Image.FLIP_LEFT_RIGHT)
    depth_flipped = np.asarray(depth_flipped)
    depth_diff = np.abs(depth_original - depth_flipped)
    depth_diff = (depth_diff - np.min(depth_diff)) / (np.max(depth_diff) - np.min(depth_diff) + 1e-6)
    depth_diff = float(np.mean(depth_diff))
    depth_confidence = float(np.exp(-depth_diff))
    
    total_reward = image_weight * sharp_original + depth_weight * depth_confidence
    
    return {
        "reward": float(total_reward),
        "image_reward": float(sharp_original),
        "depth_reward": float(depth_confidence),
        "uncertainty": float(depth_diff),
    }

def reward_rotation_augmentation_consistency(
    original_rgb,
    depth_original,
    depth_rotated: list,
    image_weight: float = 0.1,
    depth_weight: float = 0.9,
):
    sharp_original = compute_composite_image_quality(original_rgb).score
    # motion_blur_score(original_rgb)
    depth_inverse = [
        depth_original
    ]
    for i, depth in enumerate(depth_rotated):
        for flip_const in DEPTH_AUG_FUNCS[i]:
            depth = Image.fromarray(depth).transpose(flip_const)
            depth = np.asarray(depth)
        # depth_diff = np.abs(depth_original - depth)
        # depth_diff = (depth_diff - np.min(depth_diff)) / (np.max(depth_diff) - np.min(depth_diff) + 1e-6)
        depth_inverse.append(_min_max_normalize(depth))     # Normalize each depth map before stacking for variance calculation
    depth_inverse = np.stack(depth_inverse, axis=0)         # (num_augs, H, W)
    var_pixel_depth = np.var(depth_inverse, axis=0)         # Depth Estimation Uncertainty (pixel-wise variance across augmentations)
    var_pixel_depth = _min_max_normalize(var_pixel_depth)   # Normalize variance to [0, 1] for stability
    uncertainty = float(np.mean(var_pixel_depth))
    depth_confidence = float(np.exp(-uncertainty))      # Confidence = exp(-Uncertainty)
    
    total_reward = image_weight * sharp_original + depth_weight * depth_confidence
    return {
        "reward": float(total_reward),
        "image_reward": float(sharp_original),
        "depth_reward": float(depth_confidence),
        "uncertainty": float(uncertainty),
    }


def reward_edge_rgb_depth(
    rgb: np.ndarray,
    pred_depth: np.ndarray,
    edge_percentile: float = 80.0,
    min_edge_threshold: float = 0.1,
    tolerance_kernel_size: int = 5,
    beta: float = 0.5,
    image_weight: float = 0.1,
    depth_weight: float = 0.9,
) -> dict:
    sharp_original = _bounded_score(motion_blur_score(rgb), scale=0.01)
    
    rgb_gray = _to_gray_float(rgb)
    depth_gray = _normalize_float_map(pred_depth)
    depth_gray = _resize_to_match(depth_gray, rgb_gray.shape)

    rgb_edge_strength = _gradient_magnitude(rgb_gray, blur_ksize=3)
    depth_edge_strength = _gradient_magnitude(depth_gray, blur_ksize=3)

    rgb_edge_mask, rgb_edge_threshold = _edge_mask(
        rgb_edge_strength, percentile=edge_percentile, min_threshold=min_edge_threshold
    )
    depth_edge_mask, depth_edge_threshold = _edge_mask(
        depth_edge_strength, percentile=edge_percentile, min_threshold=min_edge_threshold
    )

    kernel_size = max(int(tolerance_kernel_size), 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)

    rgb_edge_dilated = cv2.dilate(rgb_edge_mask.astype(np.uint8), kernel, iterations=1) > 0
    depth_edge_dilated = cv2.dilate(depth_edge_mask.astype(np.uint8), kernel, iterations=1) > 0

    # Depth edge는 RGB 구조와 정렬되어야 하므로 precision을 더 크게 반영한다.
    precision = 1.0 if not np.any(depth_edge_mask) else float(np.mean(rgb_edge_dilated[depth_edge_mask]))
    recall = 1.0 if not np.any(rgb_edge_mask) else float(np.mean(depth_edge_dilated[rgb_edge_mask]))
    beta_sq = max(float(beta), 1e-6) ** 2
    edge_alignment = (1.0 + beta_sq) * precision * recall / (beta_sq * precision + recall + 1e-6)
    uncertainty = 1.0 - edge_alignment

    
    total_reward = image_weight * sharp_original + depth_weight * edge_alignment
    return {
        "reward": float(total_reward),
        "image_reward": float(sharp_original),
        "depth_reward": float(edge_alignment),
        "uncertainty": float(uncertainty),
    }

