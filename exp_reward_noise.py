import argparse
import os
import random
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
import depth_pro
from eval_utils.ause import compute_ause

DATA_PATH = "/issac-sim/dataset/reward_validation/NYUv2"
DEFAULT_BATCH_SIZE = 20
MIN_DEPTH = 1e-3
MAX_DEPTH = 80.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Infer-noise uncertainty estimation for Depth Anything V2. "
            "Gaussian noise is injected into an intermediate feature layer, "
            "then the variance across repeated forward passes is used as uncertainty."
        )
    )
    parser.add_argument(
        "--model",
        default="depth-anything/Depth-Anything-V2-Small-hf",
        choices=(
            "depth-anything/Depth-Anything-V2-Small-hf",
            "depth-anything/Depth-Anything-V2-Base-hf",
            "depth-anything/Depth-Anything-V2-Large-hf",
        ),
        help="Hugging Face model name for depth estimation.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help='Torch device. Examples: "cuda:0", "cuda", "cpu".',
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float32", "float16", "bfloat16"),
        help="Model/input dtype. 'auto' uses float16 on CUDA and float32 on CPU.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible noise sampling.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Validation batch size.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on the number of validation batches for quick debugging.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=8,
        help="Number of noisy forward passes used to estimate output variance.",
    )
    parser.add_argument(
        "--hook-layer",
        default="neck",
        choices=("neck", "head", "head2", "multi"),
        help=(
            "Feature location for Gaussian noise injection. "
            "'neck' uses the last neck conv, 'head' uses head.conv1, "
            "'head2' uses head.conv2, and 'multi' injects noise into all three."
        ),
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.1,
        help="Gaussian noise standard deviation.",
    )
    parser.add_argument(
        "--noise-scale",
        default="absolute",
        choices=("absolute", "feature_std"),
        help=(
            "How to scale the injected noise. "
            "'absolute' uses the raw --noise-std. "
            "'feature_std' multiplies it by the hooked feature's per-sample standard deviation."
        ),
    )
    parser.add_argument(
        "--prediction-mode",
        choices=("clean", "mean"),
        default="clean",
        help=(
            "Depth prediction used for evaluation. "
            "'clean' keeps the original model output, 'mean' uses the mean of noisy samples."
        ),
    )
    parser.add_argument(
        "--uncertainty-reduction",
        choices=("mean", "p90"),
        default="mean",
        help="How to reduce the pixel-wise variance map into one scalar uncertainty.",
    )
    parser.add_argument(
        "--variance-mode",
        choices=("normalized", "raw"),
        default="normalized",
        help=(
            "Variance map used for scalar uncertainty. "
            "'normalized' applies percentile min-max normalization for reward stability."
        ),
    )
    parser.add_argument(
        "--normalize-each-sample",
        action="store_true",
        help="Normalize each sampled depth map before computing the variance map.",
    )
    parser.add_argument(
        "--image-weight",
        type=float,
        default=0.1,
        help="Weight for the image quality reward.",
    )
    parser.add_argument(
        "--depth-weight",
        type=float,
        default=0.9,
        help="Weight for the depth confidence reward.",
    )
    parser.add_argument(
        "--save-path",
        default=DATA_PATH,
        help="Directory where reward logs are written.",
    )
    parser.add_argument(
        "--log-suffix",
        default="noise",
        help='Suffix for output files, e.g. "noise" -> sample_rewards_noise.txt.',
    )
    parser.add_argument(
        "--clear-logs",
        action="store_true",
        help="Remove existing log files before writing new results.",
    )
    return parser


def _set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _min_max_normalize(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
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


def dict_to_str(d: dict) -> str:
    return " | ".join([f"{k}: {v:.6f}" for k, v in d.items()])


def maybe_clear_logs(save_path: str, log_suffix: str) -> None:
    for filename in (
        f"sample_rewards_{log_suffix}.txt",
        f"summary_rewards_{log_suffix}.txt",
    ):
        path = os.path.join(save_path, filename)
        if os.path.exists(path):
            os.remove(path)


def write_sample_reward_result(save_path: str, steps: int, metrics: dict, log_suffix: str) -> None:
    with open(os.path.join(save_path, f"sample_rewards_{log_suffix}.txt"), "a") as f:
        log_line = "Step: {:03d} | ".format(steps) + dict_to_str(metrics) + " |\n"
        f.write(log_line)


def write_summary_result(save_path: str, metrics: dict, log_suffix: str) -> None:
    with open(os.path.join(save_path, f"summary_rewards_{log_suffix}.txt"), "w") as f:
        f.write(dict_to_str(metrics) + " |\n")


def resolve_torch_device(device_arg: str) -> torch.device:
    value = str(device_arg).strip()
    if value == "-1":
        return torch.device("cpu")
    if value.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA device '{value}' requested but no GPU is available. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(value)


def resolve_torch_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if dtype_arg == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32

    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = mapping[dtype_arg]
    if device.type != "cuda" and dtype == torch.float16:
        raise ValueError("float16 inference is only supported on CUDA devices.")
    return dtype


class GaussianFeatureNoiseInjector:
    def __init__(
        self,
        modules: Sequence[nn.Module],
        noise_std: float,
        scale_mode: str = "absolute",
        eps: float = 1e-6,
    ):
        if not modules:
            raise ValueError("At least one module is required for feature noise injection.")

        self.modules = list(modules)
        self.noise_std = float(noise_std)
        self.scale_mode = scale_mode
        self.eps = float(eps)
        self.enabled = False
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self._register()

    def _register(self) -> None:
        self.remove()
        for module in self.modules:
            self.handles.append(module.register_forward_hook(self._forward_hook))

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def _noise_scale(self, output: torch.Tensor):
        if self.scale_mode == "absolute":
            return 1.0
        if self.scale_mode == "feature_std":
            dims = tuple(range(1, output.ndim))
            scale = output.detach().float().std(dim=dims, unbiased=False, keepdim=True)
            return scale.clamp_min(self.eps).to(dtype=output.dtype)
        raise ValueError(f"Unsupported scale_mode: {self.scale_mode}")

    def _forward_hook(self, module, inputs, output):
        if not self.enabled or self.noise_std <= 0.0:
            return output
        if not torch.is_tensor(output):
            raise TypeError(
                f"Noise injection expects tensor output, got {type(output).__name__} from {module.__class__.__name__}."
            )

        scale = self._noise_scale(output)
        noise = torch.randn_like(output) * scale * self.noise_std
        return output + noise


def select_noise_modules(model: nn.Module, hook_layer: str) -> list[nn.Module]:
    if hook_layer == "neck":
        return [model.neck.convs[-1]]
    if hook_layer == "head":
        return [model.head.conv1]
    if hook_layer == "head2":
        return [model.head.conv2]
    if hook_layer == "multi":
        return [
            model.neck.convs[-1],
            model.head.conv1,
            model.head.conv2,
        ]
    raise ValueError(f"Unsupported hook_layer: {hook_layer}")


class DepthAnythingV2InferNoiseEstimator:
    def __init__(
        self,
        checkpoint: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: str = "cuda:0",
        dtype: str = "auto",
        hook_layer: str = "neck",
        noise_std: float = 0.1,
        noise_scale: str = "absolute",
    ):
        self.device = resolve_torch_device(device)
        self.dtype = resolve_torch_dtype(dtype, self.device)
        self.processor = AutoImageProcessor.from_pretrained(checkpoint, use_fast=False)
        self.model = AutoModelForDepthEstimation.from_pretrained(checkpoint)
        self.model.to(self.device)
        if self.device.type == "cuda":
            self.model.to(dtype=self.dtype)
        self.model.eval()

        noise_modules = select_noise_modules(self.model, hook_layer)
        self.noise_injector = GaussianFeatureNoiseInjector(
            modules=noise_modules,
            noise_std=noise_std,
            scale_mode=noise_scale,
        )

    def close(self) -> None:
        self.noise_injector.remove()

    @staticmethod
    def _to_pil(image: Image.Image | np.ndarray) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")

        image_np = np.asarray(image)
        if image_np.ndim == 2:
            image_np = np.stack([image_np] * 3, axis=-1)
        if image_np.dtype != np.uint8:
            image_np = np.clip(image_np, 0, 255).astype(np.uint8)
        return Image.fromarray(image_np).convert("RGB")

    @torch.no_grad()
    def _forward_depths(
        self,
        pixel_values: torch.Tensor,
        target_sizes: list[tuple[int, int]],
        enable_noise: bool,
    ) -> list[np.ndarray]:
        self.noise_injector.set_enabled(enable_noise)
        outputs = self.model(pixel_values=pixel_values, return_dict=True)
        processed = self.processor.post_process_depth_estimation(outputs, target_sizes=target_sizes)
        return [
            item["predicted_depth"].detach().cpu().float().numpy().astype(np.float32)
            for item in processed
        ]

    @torch.no_grad()
    def sample_depths(
        self,
        images: Sequence[Image.Image | np.ndarray],
        num_samples: int = 8,
    ) -> dict:
        if num_samples < 1:
            raise ValueError("num_samples must be at least 1.")

        pil_images = [self._to_pil(image) for image in images]
        target_sizes = [(image.height, image.width) for image in pil_images]
        pixel_values = self.processor(images=pil_images, return_tensors="pt")["pixel_values"].to(self.device)
        pixel_values = pixel_values.to(dtype=self.dtype)

        clean_depths = self._forward_depths(pixel_values, target_sizes, enable_noise=False)
        sampled_depths: list[list[np.ndarray]] = [[] for _ in pil_images]

        for _ in range(num_samples):
            noisy_depths = self._forward_depths(pixel_values, target_sizes, enable_noise=True)
            for idx, depth in enumerate(noisy_depths):
                sampled_depths[idx].append(depth)

        mean_depths = [
            np.mean(np.stack(depths, axis=0), axis=0).astype(np.float32)
            for depths in sampled_depths
        ]

        self.noise_injector.set_enabled(False)
        return {
            "clean_depths": clean_depths,
            "sampled_depths": sampled_depths,
            "mean_depths": mean_depths,
        }


def compute_infer_noise_uncertainty(
    sampled_depths: Sequence[np.ndarray],
    reduction: str = "mean",
    variance_mode: str = "normalized",
    normalize_each_sample: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    if not sampled_depths:
        raise ValueError("sampled_depths must not be empty.")

    stack_inputs = []
    for depth in sampled_depths:
        depth_np = np.asarray(depth, dtype=np.float32)
        if normalize_each_sample:
            depth_np = _min_max_normalize(depth_np)
        stack_inputs.append(depth_np)

    stacked = np.stack(stack_inputs, axis=0)
    variance_map_raw = np.var(stacked, axis=0).astype(np.float32)

    if variance_mode == "normalized":
        uncertainty_map = _min_max_normalize(variance_map_raw)
    elif variance_mode == "raw":
        uncertainty_map = variance_map_raw
    else:
        raise ValueError(f"Unsupported variance_mode: {variance_mode}")

    if reduction == "mean":
        uncertainty = float(np.mean(uncertainty_map))
    elif reduction == "p90":
        uncertainty = float(np.percentile(uncertainty_map, 90.0))
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")

    return variance_map_raw, uncertainty_map, uncertainty


def select_eval_prediction(clean_depth: np.ndarray, mean_depth: np.ndarray, prediction_mode: str) -> np.ndarray:
    if prediction_mode == "clean":
        return clean_depth
    if prediction_mode == "mean":
        return mean_depth
    raise ValueError(f"Unsupported prediction_mode: {prediction_mode}")


def compute_reward_info(
    rgb: np.ndarray,
    clean_depth: np.ndarray,
    mean_depth: np.ndarray,
    sampled_depths: Sequence[np.ndarray],
    args,
) -> tuple[np.ndarray, np.ndarray, dict]:
    try:
        from eval_utils.image_score import compute_composite_image_quality
    except ImportError as exc:
        raise ImportError(
            "compute_reward_info requires eval_utils.image_score and its dependencies."
        ) from exc

    pred_depth = select_eval_prediction(
        clean_depth=clean_depth,
        mean_depth=mean_depth,
        prediction_mode=args.prediction_mode,
    )
    _, uncertainty_map, uncertainty = compute_infer_noise_uncertainty(
        sampled_depths=sampled_depths,
        reduction=args.uncertainty_reduction,
        variance_mode=args.variance_mode,
        normalize_each_sample=args.normalize_each_sample,
    )
    image_reward = compute_composite_image_quality(rgb).score
    confidence = float(np.exp(-uncertainty))
    total_reward = args.image_weight * image_reward + args.depth_weight * confidence

    reward_info = {
        "reward": float(total_reward),
        "image_reward": float(image_reward),
        "depth_reward": float(confidence),
        "uncertainty": float(uncertainty),
    }
    return pred_depth, uncertainty_map, reward_info


def main() -> None:
    args = build_parser().parse_args()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "exp_reward_noise.py requires the `datasets` package to load NYUv2 validation."
        ) from exc

    _set_deterministic(args.seed)

    os.makedirs(args.save_path, exist_ok=True)
    if args.clear_logs:
        maybe_clear_logs(args.save_path, args.log_suffix)

    estimator = DepthAnythingV2InferNoiseEstimator(
        checkpoint=args.model,
        device=args.device,
        dtype=args.dtype,
        hook_layer=args.hook_layer,
        noise_std=args.noise_std,
        noise_scale=args.noise_scale,
    )

    print(
        "Infer-noise config | "
        f"model={args.model} | device={args.device} | hook={args.hook_layer} | "
        f"samples={args.num_samples} | noise_std={args.noise_std} | noise_scale={args.noise_scale}"
    )

    try:
        val_dataset = load_dataset(
            "sayakpaul/nyu_depth_v2",
            split="validation",
            trust_remote_code=True,
        )
        num_batches = len(val_dataset) // args.batch_size
        if args.max_batches is not None:
            num_batches = min(num_batches, args.max_batches)

        all_metrics: list[dict] = []
        for batch_idx in range(num_batches):
            rgbs = []
            gt_depths = []
            for offset in range(args.batch_size):
                index = batch_idx * args.batch_size + offset
                rgb = Image.fromarray(np.array(val_dataset[index]["image"]))
                depth = np.array(val_dataset[index]["depth_map"])
                rgbs.append(rgb)
                gt_depths.append(depth)

            outputs = estimator.sample_depths(rgbs, num_samples=args.num_samples)

            for sample_idx in range(len(rgbs)):
                step = batch_idx * args.batch_size + sample_idx
                rgb_np = np.array(rgbs[sample_idx])
                _, uncertainty_map, uncertainty = compute_infer_noise_uncertainty(
                    sampled_depths=outputs["sampled_depths"][sample_idx],
                    reduction=args.uncertainty_reduction,
                    variance_mode=args.variance_mode,
                    normalize_each_sample=args.normalize_each_sample,
                )
                result_info = compute_ause(
                    pred_depth=outputs["clean_depths"][sample_idx],
                    gt_depth=gt_depths[sample_idx],
                    uncertainty=uncertainty_map,
                    mask=None,
                    error_type="absrel",
                    num_steps=100,
                )
                pred_depth, _, reward_info = compute_reward_info(
                    rgb=rgb_np,
                    clean_depth=outputs["clean_depths"][sample_idx],
                    mean_depth=outputs["mean_depths"][sample_idx],
                    sampled_depths=outputs["sampled_depths"][sample_idx],
                    args=args,
                )

                metric_info = evaluate_l3_depth(
                    pred_depth,
                    gt_depths[sample_idx],
                    save_path=args.save_path,
                    steps=step,
                    save_files=False,
                )
                metrics = {**metric_info, **reward_info}
                all_metrics.append(metrics)
                write_sample_reward_result(args.save_path, step, metrics, args.log_suffix)
                print(f"NYU Sample {batch_idx * args.batch_size + sample_idx:03d} | AUSE: {result_info['ause']:.6f} | ") # , dict_to_str(result_info))
                
                
        if all_metrics:
            summary_metrics = get_eval_averages(all_metrics)
            print("Validation summary | " + dict_to_str(summary_metrics) + " |")
            write_summary_result(args.save_path, summary_metrics, args.log_suffix)
    finally:
        estimator.close()


if __name__ == "__main__":
    main()
