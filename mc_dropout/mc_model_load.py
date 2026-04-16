import os
from typing import Dict, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from transformers import AutoConfig, AutoImageProcessor, AutoModelForDepthEstimation


def load_depth_anything_v2_with_mc_dropout(
    checkpoint: str = "depth-anything/Depth-Anything-V2-Base-hf",
    mc_dropout_p: float = 0.1,
    device: Union[str, torch.device] = None,
):
    """
    Load a Hugging Face Depth Anything V2 model with non-zero dropout probabilities
    so that MC dropout can actually work at inference time.

    Args:
        checkpoint: HF model name
        mc_dropout_p: dropout probability to inject into the backbone
        device: "cuda", "cpu", or torch.device

    Returns:
        image_processor, model, device
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    # Load config first, then override dropout probabilities before model construction.
    config = AutoConfig.from_pretrained(checkpoint)

    # DINOv2-based backbones commonly expose these two fields.
    if hasattr(config, "backbone_config") and config.backbone_config is not None:
        if hasattr(config.backbone_config, "hidden_dropout_prob"):
            config.backbone_config.hidden_dropout_prob = mc_dropout_p
        if hasattr(config.backbone_config, "attention_probs_dropout_prob"):
            config.backbone_config.attention_probs_dropout_prob = mc_dropout_p
    else:
        if hasattr(config, "hidden_dropout_prob"):
            config.hidden_dropout_prob = mc_dropout_p
        if hasattr(config, "attention_probs_dropout_prob"):
            config.attention_probs_dropout_prob = mc_dropout_p

    image_processor = AutoImageProcessor.from_pretrained(checkpoint)
    model = AutoModelForDepthEstimation.from_pretrained(checkpoint, config=config)
    model.to(device)

    return image_processor, model, device


def enable_mc_dropout_only(model: nn.Module) -> None:
    """
    Set the whole model to eval mode, but enable dropout layers only.
    This is the standard way to do MC dropout at inference time.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()

@torch.no_grad()
def mc_dropout_depth_inference_batch(
    images: Union[list, tuple],
    image_processor,
    model: nn.Module,
    device: Union[str, torch.device],
    num_samples: int = 20,
    normalize_each_sample: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Run MC dropout inference on a batch of images.

    Args:
        images: list of file paths or PIL.Images
        image_processor: HF AutoImageProcessor
        model: HF depth model with dropout injected
        device: torch device
        num_samples: number of stochastic forward passes
        normalize_each_sample:
            False -> compute std on raw predicted depth
            True  -> normalize each sample to [0, 1] before std
                     (useful for relative-depth models when you care more about
                      relative uncertainty map shape than absolute scale)
    Returns:
        dict containing:
            mean_depths: (N, H, W) float32
            std_depths:  (N, H, W) float32
            all_depths:  (N, T, H, W) float32
    """ 
    batch_size = len(images)
    orig_sizes = []
    processed_images = []
    for img in images:
        if isinstance(img, str):
            img = Image.open(img).convert("RGB")
        else:
            img = img.convert("RGB")
        orig_sizes.append(img.size)
        processed_images.append(img)

    inputs = image_processor(images=processed_images, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)

    enable_mc_dropout_only(model)

    batch_preds = []
    for _ in range(num_samples):
        outputs = model(pixel_values=pixel_values)
        pred = outputs.predicted_depth

        if pred.ndim == 3:
            pred = pred.unsqueeze(1)  # [B, 1, H, W]

        # Resize back to original image resolutions
        resized_preds = []
        for i in range(batch_size):
            orig_w, orig_h = orig_sizes[i]
            resized_pred = F.interpolate(
                pred[i : i + 1],  # [1, C, H, W]
                size=(orig_h, orig_w),
                mode="bicubic",
                align_corners=False,
            ).squeeze(0)  # [C, H, W]
            resized_preds.append(resized_pred)

        resized_preds = torch.stack(resized_preds, dim=0)  # [B, C, H, W]

        if normalize_each_sample:
            sample_min = resized_preds.view(batch_size, -1).min(dim=1)[0].view(batch_size, 1, 1, 1)
            sample_max = resized_preds.view(batch_size, -1).max(dim=1)[0].view(batch_size, 1, 1, 1)
            resized_preds = (resized_preds - sample_min) / (sample_max - sample_min + 1e-8)

        batch_preds.append(resized_preds)

    batch_preds = torch.stack(batch_preds, dim=1)  # [B, T, C, H, W]

    mean_depths = batch_preds.mean(dim=1).squeeze(2)  # [B, H, W]
    std_depths = batch_preds.std(dim=1, unbiased=False).squeeze(2)  # [B, H, W]

    return {
        "mean_depths": mean_depths.cpu().float().numpy(),
        "std_depths": std_depths.cpu().float().numpy(),
        "all_depths": batch_preds.cpu().float().numpy(),
    }  


@torch.no_grad()
def mc_dropout_depth_inference(
    image: Union[str, Image.Image],
    image_processor,
    model: nn.Module,
    device: Union[str, torch.device],
    num_samples: int = 20,
    normalize_each_sample: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Run MC dropout inference on one image.

    Args:
        image: file path or PIL.Image
        image_processor: HF AutoImageProcessor
        model: HF depth model with dropout injected
        device: torch device
        num_samples: number of stochastic forward passes
        normalize_each_sample:
            False -> compute std on raw predicted depth
            True  -> normalize each sample to [0, 1] before std
                     (useful for relative-depth models when you care more about
                      relative uncertainty map shape than absolute scale)

    Returns:
        dict containing:
            mean_depth: (H, W) float32
            std_depth:  (H, W) float32
            all_depths: (T, H, W) float32
    """
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    else:
        image = image.convert("RGB")

    orig_w, orig_h = image.size

    inputs = image_processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)

    enable_mc_dropout_only(model)

    preds = []
    for _ in range(num_samples):
        outputs = model(pixel_values=pixel_values)

        # HF depth models typically return predicted_depth of shape [B, H, W]
        pred = outputs.predicted_depth

        if pred.ndim == 3:
            pred = pred.unsqueeze(1)  # [B, 1, H, W]

        # Resize back to original image resolution
        pred = F.interpolate(
            pred,
            size=(orig_h, orig_w),
            mode="bicubic",
            align_corners=False,
        )

        pred = pred.squeeze(0).squeeze(0)  # [H, W]

        if normalize_each_sample:
            pred_min = pred.min()
            pred_max = pred.max()
            pred = (pred - pred_min) / (pred_max - pred_min + 1e-8)

        preds.append(pred)

    preds = torch.stack(preds, dim=0)  # [T, H, W]

    mean_depth = preds.mean(dim=0)
    std_depth = preds.std(dim=0, unbiased=False)

    return {
        "mean_depth": mean_depth.cpu().float().numpy(),
        "std_depth": std_depth.cpu().float().numpy(),
        "all_depths": preds.cpu().float().numpy(),
    }


def to_uint8_vis(x: np.ndarray) -> np.ndarray:
    """
    Convert a float map to uint8 visualization.
    """
    x = x.astype(np.float32)
    x = x - x.min()
    x = x / (x.max() + 1e-8)
    x = (x * 255.0).clip(0, 255).astype(np.uint8)
    return x


if __name__ == "__main__":
    checkpoint = "depth-anything/Depth-Anything-V2-Base-hf"
    image_path = "test.jpg"   # change this to your image path

    image_processor, model, device = load_depth_anything_v2_with_mc_dropout(
        checkpoint=checkpoint,
        mc_dropout_p=0.1,
    )

    result = mc_dropout_depth_inference(
        image=image_path,
        image_processor=image_processor,
        model=model,
        device=device,
        num_samples=30,
        normalize_each_sample=False,  # try True as well for relative-depth uncertainty maps
    )

    mean_depth = result["mean_depth"]
    std_depth = result["std_depth"]

    mean_vis = to_uint8_vis(mean_depth)
    std_vis = to_uint8_vis(std_depth)

    Image.fromarray(mean_vis).save("depth_mean.png")
    Image.fromarray(std_vis).save("depth_uncertainty_std.png")

    print("Saved:")
    print(" - depth_mean.png")
    print(" - depth_uncertainty_std.png")
    print(f"mean_depth shape: {mean_depth.shape}")
    print(f"std_depth shape:  {std_depth.shape}")
    print(f"uncertainty range: min={std_depth.min():.6f}, max={std_depth.max():.6f}")