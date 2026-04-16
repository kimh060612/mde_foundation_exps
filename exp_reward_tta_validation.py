import argparse
import os
import random

import numpy as np
import torch
from PIL import Image
from transformers import pipeline
from datasets import load_dataset
from eval_utils.ause import compute_ause
from eval_utils.motion_blur import motion_blur_score
import depth_pro
from image_utils.depth_pro_image import process_rgb_pil
from eval_utils.image_score import compute_composite_image_quality
from eval_utils.tta_transforms import (
    TTATransform,
    build_tta_inference_batch,
    compute_tta_uncertainty,
    default_recommended_tta_transforms,
    invert_tta_depth_predictions,
)


DATA_PATH = "/issac-sim/dataset/reward_validation/NYUv2"
MIN_DEPTH = 1e-3
MAX_DEPTH = 80.0
SUB_DATA_PATH = [
    "kaya_rendering",
    # "kaya_rendering_dark"
]
ISO_LIST = [400, 600, 800, 1000, 1600]
SHUTTER_TIME_LIST = [0.002, 0.004, 0.008, 0.016, 0.032]
BATCH_SIZE = 20
CHUNK_SIZE = 100
SPEED_SIZE = 500
CAR_SPEED = [np.pi * 1.0 / 12, np.pi * 2.0 / 12]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run TTA-based reward analysis with recommended horizontal-flip, x-shift, and zoom transforms."
    )
    parser.add_argument(
        "--model",
        default="depth-anything/Depth-Anything-V2-Small-hf",
        choices=(
            "depth-anything/Depth-Anything-V2-Small-hf",
            "depth-anything/Depth-Anything-V2-Base-hf",
            "depth-anything/Depth-Anything-V2-Large-hf",
            "depth-pro"
        ),
        help="Hugging Face model name for depth-estimation pipeline.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help='Pipeline device. Examples: "cuda:0", "cpu", "-1".',
    )
    parser.add_argument(
        "--log-suffix",
        default="tta",
        help='Suffix for output files, e.g. "tta" -> sample_rewards_tta.txt.',
    )
    parser.add_argument(
        "--prediction-mode",
        choices=("identity", "mean"),
        default="identity",
        help="Prediction used for depth evaluation: identity sample or mean of inverse-TTA predictions.",
    )
    parser.add_argument(
        "--uncertainty-reduction",
        choices=("mean", "p90"),
        default="mean",
        help="How to reduce the pixel-wise variance map into one scalar uncertainty.",
    )
    parser.add_argument(
        "--image-weight",
        type=float,
        default=0.1,
        help="Weight for image quality reward.",
    )
    parser.add_argument(
        "--depth-weight",
        type=float,
        default=0.9,
        help="Weight for confidence reward.",
    )
    parser.add_argument(
        "--disable-hflip",
        action="store_true",
        help="Disable horizontal flip from the recommended TTA set.",
    )
    parser.add_argument(
        "--shift-ratios",
        type=float,
        nargs="*",
        default=[-0.03, 0.03],
        help="Horizontal shift ratios relative to width. Example: --shift-ratios -0.02 0.02",
    )
    parser.add_argument(
        "--zoom-factors",
        type=float,
        nargs="*",
        default=[0.95, 1.05],
        help="Center zoom factors. Example: --zoom-factors 0.97 1.03",
    )
    parser.add_argument(
        "--gaussian-noise-stds",
        type=float,
        nargs="*",
        default=[],
        help="Gaussian noise stds on RGB normalized to [0, 1]. Example: --gaussian-noise-stds 0.02 0.05",
    )
    parser.add_argument(
        "--brightness-factors",
        type=float,
        nargs="*",
        default=[],
        help="Brightness multipliers. Values below 1.0 darken the image. Example: --brightness-factors 0.8 0.9",
    )
    parser.add_argument(
        "--color-jitter-strengths",
        type=float,
        nargs="*",
        default=[],
        help=(
            "Strengths for deterministic contrast/saturation jitter. "
            "Each value adds two transforms with opposite directions."
        ),
    )
    parser.add_argument(
        "--clear-logs",
        action="store_true",
        help="Remove existing TTA log files before writing new results.",
    )
    return parser


def _set_deterministic() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_pipeline_device(device_arg: str):
    value = str(device_arg).strip()
    if value == "cpu":
        return -1
    if value.lstrip("-").isdigit():
        return int(value)
    return value


def load_rgb_depth_pair(data_path, sub_data_path, speed_idx, iso_idx, st_idx):
    rgb_images = []
    depth_maps = []

    for i in range(BATCH_SIZE):
        data_idx = speed_idx * SPEED_SIZE + iso_idx * CHUNK_SIZE + st_idx * BATCH_SIZE + i
        rgb_path = os.path.join(data_path, sub_data_path, "rgb", f"rgb_{data_idx:03d}.npy")
        depth_path = os.path.join(data_path, sub_data_path, "depth", f"depth_{data_idx:03d}.npy")
        rgb_images.append(Image.fromarray(np.load(rgb_path)))
        depth_maps.append(np.load(depth_path))

    return rgb_images, depth_maps


def compute_errors_numpy(
    gt,
    pred,
    min_depth=MIN_DEPTH,
    max_depth=MAX_DEPTH,
    align_mode="scale_shift",
    eps=1e-8,
):
    gt = np.asarray(gt).astype(np.float64)
    pred = np.asarray(pred).astype(np.float64)

    valid = np.isfinite(gt) & np.isfinite(pred)
    valid &= (gt > min_depth) & (gt < max_depth)
    valid &= (pred > 0)
    if valid.sum() == 0:
        raise ValueError("No valid pixels found for evaluation.")

    gt_valid = gt[valid]
    pred_valid = pred[valid]

    if align_mode == "scale_shift":
        a = np.stack([pred_valid, np.ones_like(pred_valid)], axis=1)
        x, _, _, _ = np.linalg.lstsq(a, gt_valid, rcond=None)
        scale, shift = x
        pred_valid = scale * pred_valid + shift
    elif align_mode is not None:
        raise ValueError(f"Unknown align_mode: {align_mode}")

    pred_valid = np.clip(pred_valid, min_depth, max_depth)
    gt_valid = np.clip(gt_valid, min_depth, max_depth)

    thresh = np.maximum(gt_valid / (pred_valid + eps), pred_valid / (gt_valid + eps))
    a1 = (thresh < 1.25).mean()
    a2 = (thresh < 1.25 ** 2).mean()
    a3 = (thresh < 1.25 ** 3).mean()
    rmse = np.sqrt(np.mean((gt_valid - pred_valid) ** 2))
    rmse_log = np.sqrt(np.mean((np.log(gt_valid + eps) - np.log(pred_valid + eps)) ** 2))
    abs_rel = np.mean(np.abs(gt_valid - pred_valid) / (gt_valid + eps))
    sq_rel = np.mean(((gt_valid - pred_valid) ** 2) / (gt_valid + eps))

    return {
        "abs_rel": float(abs_rel),
        "sq_rel": float(sq_rel),
        "rmse": float(rmse),
        "rmse_log": float(rmse_log),
        "a1": float(a1),
        "a2": float(a2),
        "a3": float(a3),
    }

def evaluate_l3_depth_metric(
    pred_depth, gt_depth, steps=0,
):
    pred_depth = pred_depth.flatten()
    gt_depth = gt_depth.flatten()

    mask = np.logical_and(gt_depth > MIN_DEPTH, gt_depth < MAX_DEPTH)
    pred_depth = pred_depth[mask]
    gt_depth = gt_depth[mask]
    # gt_depth = 1 / gt_depth

    metrics = compute_errors_numpy(gt_depth, pred_depth, align_mode=None)
    print(
        "[MMDE Result on step {:03d}] | abs_rel: {:.2f} | sq_rel {:.2f} | rmse {:.2f} | "
        "rmse_log {:.2f} | a1 {:.2f} | a2 {:.2f} | a3 {:.2f} |".format(
            steps,
            metrics["abs_rel"],
            metrics["sq_rel"],
            metrics["rmse"],
            metrics["rmse_log"],
            metrics["a1"],
            metrics["a2"],
            metrics["a3"],
        )
    )
    return metrics


def evaluate_l3_depth(pred_depth, gt_depth, save_path="", steps=0, save_files=False):
    if save_files:
        np.save(f"{save_path}/pred_mde_{steps:03d}.npy", pred_depth)

    pred_depth = pred_depth.flatten()
    gt_depth = gt_depth.flatten()

    mask = np.logical_and(gt_depth > MIN_DEPTH, gt_depth < MAX_DEPTH)
    pred_depth = pred_depth[mask]
    gt_depth = gt_depth[mask]
    gt_depth = 1 / gt_depth

    metrics = compute_errors_numpy(gt_depth, pred_depth)
    print(
        "[MDE Result on step {:03d}] | abs_rel: {:.2f} | sq_rel {:.2f} | rmse {:.2f} | "
        "rmse_log {:.2f} | a1 {:.2f} | a2 {:.2f} | a3 {:.2f} |".format(
            steps,
            metrics["abs_rel"],
            metrics["sq_rel"],
            metrics["rmse"],
            metrics["rmse_log"],
            metrics["a1"],
            metrics["a2"],
            metrics["a3"],
        )
    )
    return metrics


def get_eval_averages(metrics_list):
    avg_metrics = {}
    for key in metrics_list[0].keys():
        avg_metrics[key] = np.mean([metric[key] for metric in metrics_list])
    return avg_metrics


def dict_to_str(d):
    return " | ".join([f"{k}: {v:.6f}" for k, v in d.items()])


def write_reward_results(save_path, car_speed, iso, shutter_time, metrics, log_suffix):
    with open(os.path.join(save_path, f"cam_param_rewards_{log_suffix}.txt"), "a") as f:
        log_line = "Car Speed: {:.4f} | ISO: {} | Shutter Time: {} | ".format(
            CAR_SPEED[car_speed], ISO_LIST[iso], SHUTTER_TIME_LIST[shutter_time]
        ) + dict_to_str(metrics) + " |\n"
        f.write(log_line)


def write_sample_reward_result(save_path, steps, metrics, log_suffix):
    with open(os.path.join(save_path, f"sample_rewards_{log_suffix}.txt"), "a") as f:
        log_line = "Step: {:03d} | ".format(steps) + dict_to_str(metrics) + " |\n"
        f.write(log_line)


def maybe_clear_logs(save_path: str, log_suffix: str) -> None:
    for filename in (
        f"sample_rewards_{log_suffix}.txt",
        f"cam_param_rewards_{log_suffix}.txt",
    ):
        path = os.path.join(save_path, filename)
        if os.path.exists(path):
            os.remove(path)


def select_eval_prediction(
    inverse_depths: list[np.ndarray],
    transforms: list[TTATransform],
    prediction_mode: str,
) -> np.ndarray:
    if prediction_mode == "mean":
        return np.mean(np.stack(inverse_depths, axis=0), axis=0)

    for idx, transform in enumerate(transforms):
        if transform.kind == "identity":
            return inverse_depths[idx]

    raise ValueError('prediction_mode="identity" requires an identity transform in the TTA set.')


def build_recommended_transform_list(args) -> list[TTATransform]:
    return default_recommended_tta_transforms(
        include_identity=True,
        include_hflip=not args.disable_hflip,
        shift_ratios=tuple(args.shift_ratios),
        zoom_factors=tuple(args.zoom_factors),
        gaussian_noise_stds=tuple(args.gaussian_noise_stds),
        brightness_factors=tuple(args.brightness_factors),
        color_jitter_strengths=tuple(args.color_jitter_strengths),
    )


def compute_reward_info(
    rgb: np.ndarray,
    inverse_depths: list[np.ndarray],
    transforms: list[TTATransform],
    args,
) -> tuple[np.ndarray, dict]:
    pred_depth = select_eval_prediction(
        inverse_depths=inverse_depths,
        transforms=transforms,
        prediction_mode=args.prediction_mode,
    )
    variance_map, uncertainty = compute_tta_uncertainty(
        inverse_depths=inverse_depths,
        reduction=args.uncertainty_reduction,
    )
    image_reward = compute_composite_image_quality(rgb).score
    # motion_blur_score(rgb)
    confidence = float(np.exp(-uncertainty))
    total_reward = args.image_weight * image_reward + args.depth_weight * confidence

    reward_info = {
        "reward": float(total_reward),
        "image_reward": float(image_reward),
        "depth_reward": float(confidence),
        "uncertainty": float(uncertainty),
    }
    return pred_depth, reward_info, variance_map


def main() -> None:
    args = build_parser().parse_args()
    _set_deterministic()

    transforms = build_recommended_transform_list(args)
    transform_names = ", ".join(transform.name for transform in transforms)
    print(f"Using TTA transforms: {transform_names}")
    val_dataset = load_dataset("sayakpaul/nyu_depth_v2", split="validation", trust_remote_code = True)
    NUM_NYU_SAMPLES = len(val_dataset) // BATCH_SIZE
    
    if args.model.startswith("depth-pro"):
        model_pro, transform = depth_pro.create_model_and_transforms(device=resolve_pipeline_device(args.device))
        model_pro.eval()
        for i in range(NUM_NYU_SAMPLES):
            rgbs = []
            gt_depths = []
            for b in range(BATCH_SIZE):
                index = i * BATCH_SIZE + b
                rgb = Image.fromarray(np.array(val_dataset[index]["image"]))
                depth = np.array(val_dataset[index]["depth_map"])
                rgbs.append(rgb)
                gt_depths.append(depth)
            
            infer_list, tta_transforms = build_tta_inference_batch(rgbs, transforms)
            np_rgb_infer = np.stack([transform(np.array(rgb)).cpu().numpy() for rgb in infer_list], axis=0)
            t_rgb = torch.from_numpy(np_rgb_infer).to(resolve_pipeline_device(args.device))
            pred_depths = model_pro.infer(t_rgb)
            t_pred_depth = pred_depths["depth"]  # Depth in [m]., B X H X W
            pred_list = [ { "depth": np.array(pred_depth.cpu()) } for pred_depth in t_pred_depth ]
            inverse_depth_groups = invert_tta_depth_predictions(
                predictions=pred_list,
                transforms=tta_transforms,
                num_original_images=len(rgbs),
            )
            
            metrics_list = []
            for b in range(BATCH_SIZE):
                gt_depth = gt_depths[b]
                rgb = np.array(rgbs[b])
                pred_depth, reward_info, variance_map = compute_reward_info(
                    rgb=rgb,
                    inverse_depths=inverse_depth_groups[b],
                    transforms=tta_transforms,
                    args=args,
                )
                
                step = i * BATCH_SIZE + b
                metric_info = evaluate_l3_depth_metric(
                    pred_depth,
                    gt_depth,
                    steps=step
                )
                metrics = {**metric_info, **reward_info}
                metrics_list.append(metrics)
                write_sample_reward_result(DATA_PATH, step, metrics, args.log_suffix)
                index = i * BATCH_SIZE + b
                np.save(os.path.join(DATA_PATH, "pred_depth", f"pred_depth_{index:03d}.npy"), pred_depth)
                np.save(os.path.join(DATA_PATH, "variance_map", f"variance_map_{index:03d}.npy"), variance_map)
                np.save(os.path.join(DATA_PATH, "rgb", f"rgb_{index:03d}.npy"), rgb)
                np.save(os.path.join(DATA_PATH, "gt_depth", f"gt_depth_{index:03d}.npy"), gt_depth)                
    
    elif args.model.startswith("depth-anything"):
        depth_pipe = pipeline(
            task="depth-estimation",
            model=args.model,
            device=resolve_pipeline_device(args.device),
        )
        if not os.path.exists(os.path.join(DATA_PATH, "pred_depth")):
            os.makedirs(os.path.join(DATA_PATH, "pred_depth"))
        if not os.path.exists(os.path.join(DATA_PATH, "variance_map")):
            os.makedirs(os.path.join(DATA_PATH, "variance_map"))        
        if not os.path.exists(os.path.join(DATA_PATH, "rgb")):
            os.makedirs(os.path.join(DATA_PATH, "rgb"))
        if not os.path.exists(os.path.join(DATA_PATH, "gt_depth")):
            os.makedirs(os.path.join(DATA_PATH, "gt_depth"))
        ause_list = []
        
        for i in range(NUM_NYU_SAMPLES):
            rgbs = []
            gt_depths = []
            for b in range(BATCH_SIZE):
                index = i * BATCH_SIZE + b
                rgb = Image.fromarray(np.array(val_dataset[index]["image"]))
                depth = np.array(val_dataset[index]["depth_map"])
                rgbs.append(rgb)
                gt_depths.append(depth)
            
            infer_list, tta_transforms = build_tta_inference_batch(rgbs, transforms)
            pred_depths = depth_pipe(infer_list)
            inverse_depth_groups = invert_tta_depth_predictions(
                predictions=pred_depths,
                transforms=tta_transforms,
                num_original_images=len(rgbs),
            )

            metrics_list = []
            for b in range(BATCH_SIZE):
                gt_depth = gt_depths[b]
                rgb = np.array(rgbs[b])
                pred_depth, reward_info, variance_map = compute_reward_info(
                    rgb=rgb,
                    inverse_depths=inverse_depth_groups[b],
                    transforms=tta_transforms,
                    args=args,
                )
                
                result_info = compute_ause(
                    pred_depth=pred_depth,
                    gt_depth=1.0 / gt_depth,
                    uncertainty=variance_map,
                    mask=None,
                    error_type="absrel",
                    num_steps=100,
                )
                ause_list.append(result_info["ause"])
                
                step = i * BATCH_SIZE + b
                metric_info = evaluate_l3_depth(
                    pred_depth,
                    gt_depth,
                    save_path=os.path.join(DATA_PATH, "pred_depth"),
                    steps=step,
                    save_files=False,
                )
                metrics = { **metric_info, **reward_info, "ause": float(result_info["ause"]) }
                print(f"[Uncertainty] Step {step:03d} | AUSE: {result_info['ause']:.6f} | Reward: {reward_info['reward']:.6f}")
                metrics_list.append(metrics)
                write_sample_reward_result(DATA_PATH, step, metrics, args.log_suffix)
                index = i * BATCH_SIZE + b
                np.save(os.path.join(DATA_PATH, "pred_depth", f"pred_depth_{index:03d}.npy"), pred_depth)
                np.save(os.path.join(DATA_PATH, "variance_map", f"variance_map_{index:03d}.npy"), variance_map)
                np.save(os.path.join(DATA_PATH, "rgb", f"rgb_{index:03d}.npy"), rgb)
                np.save(os.path.join(DATA_PATH, "gt_depth", f"gt_depth_{index:03d}.npy"), gt_depth)                
            avg_metrics = get_eval_averages(metrics_list)
            print(f"[Average Metrics for batch {i:03d}] " + dict_to_str(avg_metrics))
        
        print(f"Overall AUSE across all samples: {np.mean(ause_list):.6f}")
        
if __name__ == "__main__":
    main()
