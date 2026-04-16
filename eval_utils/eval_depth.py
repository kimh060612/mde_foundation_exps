import numpy as np
import torch.nn as nn
from torchvision import transforms

MIN_DEPTH = 1e-3
MAX_DEPTH = 80

def compute_errors_numpy(
    gt,
    pred,
    min_depth=1e-3,
    max_depth=80.0,
    align_mode=None,   # None, "median", "scale_shift"
    eps=1e-8,
):
    """
    Compute depth estimation metrics between predicted and ground-truth depth.

    Args:
        gt (np.ndarray): ground truth depth, shape [H, W] or [N]
        pred (np.ndarray): predicted depth, same shape as gt
        min_depth (float): minimum valid depth
        max_depth (float): maximum valid depth
        align_mode (str or None):
            - None: no alignment
            - "median": median scaling for relative depth
            - "scale_shift": least-squares scale+shift alignment
        eps (float): small value to avoid division by zero

    Returns:
        abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3
    """
    gt = np.asarray(gt).astype(np.float64)
    pred = np.asarray(pred).astype(np.float64)

    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt {gt.shape}, pred {pred.shape}")

    # 1) valid mask
    valid = np.isfinite(gt) & np.isfinite(pred)
    valid &= (gt > min_depth) & (gt < max_depth)
    valid &= (pred > 0)

    if valid.sum() == 0:
        raise ValueError("No valid pixels found for evaluation.")

    gt_valid = gt[valid]
    pred_valid = pred[valid]

    # 2) optional alignment for relative-depth prediction
    if align_mode is not None:
        if align_mode == "median":
            scale = np.median(gt_valid) / (np.median(pred_valid) + eps)
            pred_valid = pred_valid * scale

        elif align_mode == "scale_shift":
            # solve: gt ≈ s * pred + t
            A = np.stack([pred_valid, np.ones_like(pred_valid)], axis=1)  # [N, 2]
            x, _, _, _ = np.linalg.lstsq(A, gt_valid, rcond=None)
            s, t = x
            pred_valid = s * pred_valid + t

        else:
            raise ValueError(f"Unknown align_mode: {align_mode}")

    # 3) clamp after alignment
    pred_valid = np.clip(pred_valid, min_depth, max_depth)
    gt_valid = np.clip(gt_valid, min_depth, max_depth)

    # 4) metrics
    thresh = np.maximum(gt_valid / (pred_valid + eps), pred_valid / (gt_valid + eps))
    a1 = (thresh < 1.25).mean()
    a2 = (thresh < 1.25 ** 2).mean()
    a3 = (thresh < 1.25 ** 3).mean()

    rmse = np.sqrt(np.mean((gt_valid - pred_valid) ** 2))
    rmse_log = np.sqrt(np.mean((np.log(gt_valid + eps) - np.log(pred_valid + eps)) ** 2))

    abs_rel = np.mean(np.abs(gt_valid - pred_valid) / (gt_valid + eps))
    sq_rel = np.mean(((gt_valid - pred_valid) ** 2) / (gt_valid + eps))

    return abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3

def evaluate_l3_depth(
    pred_depth, gt_depth,
    save_path = "",
    steps=0,
    save_files = True,
):
    if save_files:
        np.save(f"{save_path}/pred_mde_{steps:03d}.npy", pred_depth)
    
    pred_depth = pred_depth.flatten()
    gt_depth = gt_depth.flatten()
    
    mask = np.logical_and(gt_depth > MIN_DEPTH, gt_depth < MAX_DEPTH)
    pred_depth = pred_depth[mask]
    gt_depth = gt_depth[mask]
    
    gt_depth = 1 / gt_depth
    abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3 = compute_errors_numpy(
        gt_depth, pred_depth, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH, align_mode="scale_shift"
    )
    print("[MDE Result on step {:03d}] | abs_rel: {:.2f} |  sq_rel {:.2f} | rmse {:.2f} | rmse_log {:.2f} | a1 {:.2f} | a2 {:.2f} | a3 {:.2f} |".format(steps, abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3))
    
    if save_files:
        with open(f"{save_path}/individual_pred_performance.txt", "a") as f:
            f.write("Step {:03d} | abs_rel: {:.2f} |  sq_rel {:.2f} | rmse {:.2f} | rmse_log {:.2f} | a1 {:.2f} | a2 {:.2f} | a3 {:.2f} |\n".format(steps, abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3))
    
    return {
        "abs_rel": abs_rel,
        "sq_rel": sq_rel,
        "rmse": rmse,
        "rmse_log": rmse_log,
        "a1": a1,
        "a2": a2,
        "a3": a3
    }

def get_eval_averages(metrics_list):
    avg_metrics = {}
    for key in metrics_list[0].keys():
        avg_metrics[key] = np.mean([ m[key] for m in metrics_list ])
    return avg_metrics