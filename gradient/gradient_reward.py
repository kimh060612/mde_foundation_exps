import torch
import torch.nn.functional as F
from typing import Callable, List, Optional, Union, Tuple
from PIL import Image
import numpy as np

from transformers import AutoImageProcessor, AutoModelForDepthEstimation

def check_tensor(name, x):
    print(
        f"{name}: shape={tuple(x.shape)}, dtype={x.dtype}, device={x.device}, "
        f"finite={torch.isfinite(x).all().item()}, "
        f"nan={torch.isnan(x).any().item()}, "
        f"inf={torch.isinf(x).any().item()}"
    )


class GradientUncertaintyEstimator:
    def __init__(
        self,
        model: torch.nn.Module,
        feature_modules: Union[torch.nn.Module, List[torch.nn.Module]],
        model_forward_fn: Optional[Callable[[torch.nn.Module, torch.Tensor], torch.Tensor]] = None,
        use_abs_grad: bool = True,
        eps: float = 1e-8,
    ):
        self.model = model
        if not isinstance(feature_modules, (list, tuple)):
            feature_modules = [feature_modules]
        self.feature_modules = list(feature_modules)
        self.model_forward_fn = model_forward_fn
        self.use_abs_grad = use_abs_grad
        self.eps = eps

        self._forward_handles = []
        self._captured_features = []

    def _clear_captured(self):
        self._captured_features = []

    def _register_hooks(self):
        self._remove_hooks()
        self._captured_features = []

        def forward_hook(module, inputs, output):
            if isinstance(output, (tuple, list)):
                raise ValueError(
                    "Hooked module returned tuple/list. "
                    "Please choose a module whose output is a Tensor."
                )
            if not torch.is_tensor(output):
                raise ValueError("Hooked module output is not a Tensor.")
            output.retain_grad()
            self._captured_features.append(output)

        for m in self.feature_modules:
            h = m.register_forward_hook(forward_hook)
            self._forward_handles.append(h)

    def _remove_hooks(self):
        for h in self._forward_handles:
            h.remove()
        self._forward_handles = []

    def _forward_depth(self, x: torch.Tensor) -> torch.Tensor:
        if self.model_forward_fn is not None:
            depth = self.model_forward_fn(self.model, x)
        else:
            out = self.model(x)
            if torch.is_tensor(out):
                depth = out
            elif isinstance(out, dict):
                if "predicted_depth" in out:
                    depth = out["predicted_depth"]
                elif "depth" in out:
                    depth = out["depth"]
                else:
                    raise KeyError("Could not infer depth key from dict output.")
            else:
                raise TypeError("Unsupported model output type.")

        if depth.ndim == 3:
            depth = depth.unsqueeze(1)
        elif depth.ndim != 4:
            raise ValueError(f"Expected depth ndim 3 or 4, got {depth.ndim}")

        if depth.shape[1] != 1:
            raise ValueError(f"Expected [B,1,H,W], got {tuple(depth.shape)}")

        return depth

    @staticmethod
    def _hflip(x: torch.Tensor) -> torch.Tensor:
        return torch.flip(x, dims=[-1])

    def _normalize_per_sample(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x_flat = x.view(b, -1)
        x_min = x_flat.min(dim=1, keepdim=True).values.view(b, 1, 1, 1)
        x_max = x_flat.max(dim=1, keepdim=True).values.view(b, 1, 1, 1)
        return (x - x_min) / (x_max - x_min + self.eps)

    def _combine_multi_layer(self, layer_uncertainties: List[torch.Tensor], mode: str) -> torch.Tensor:
        stack = torch.stack(layer_uncertainties, dim=0)  # [L,B,1,H,W]
        if mode == "max":
            return stack.max(dim=0).values
        if mode == "mean":
            return stack.mean(dim=0)
        if mode == "var":
            return stack.var(dim=0, unbiased=False)
        raise ValueError(f"Unknown combine mode: {mode}")

    @torch.enable_grad()
    def __call__(
        self,
        x: torch.Tensor,
        combine_mode: str = "max",
        loss_type: str = "l2",
        stop_ref_grad: bool = True,
    ):
        self.model.eval()
        self._register_hooks()
        self._clear_captured()
        self.model.zero_grad(set_to_none=True)

        depth = self._forward_depth(x)      # [B,1,h,w]
        out_h, out_w = depth.shape[-2:]

        x_flip = self._hflip(x)
        depth_flip = self._forward_depth(x_flip)
        depth_ref = self._hflip(depth_flip)

        if stop_ref_grad:
            depth_ref = depth_ref.detach()

        diff = depth - depth_ref
        check_tensor("depth", depth)
        check_tensor("depth_ref", depth_ref)
        check_tensor("diff", diff)

        # per_sample_loss = diff.pow(2).flatten(1).mean(dim=1)
        # print("per_sample_loss:", per_sample_loss)
        # print("diff abs max:", diff.abs().max().item())
        
        if loss_type == "l2":
            loss = (depth - depth_ref).pow(2).mean()
        elif loss_type == "l1":
            loss = (depth - depth_ref).abs().mean()
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")

        print(f"[DEBUG] loss: {loss.item():.6f}")
        loss.backward()

        if len(self._captured_features) == 0:
            self._remove_hooks()
            raise RuntimeError("No hooked features were captured.")

        layer_uncertainties = []
        for feat in self._captured_features:
            if feat.grad is None:
                continue

            grad = feat.grad
            if self.use_abs_grad:
                grad = grad.abs()

            grad = grad.float()
            grad_map = grad.max(dim=1, keepdim=True).values

            grad_map = F.interpolate(
                grad_map,
                size=(out_h, out_w),
                mode="bilinear",
                align_corners=False,
            )
            grad_map = self._normalize_per_sample(grad_map)
            # print(f"[DEBUG] grad_map range: {grad_map.min().item():.6f}, {grad_map.max().item():.6f}, mean: {grad_map.mean().item():.6f}")
            layer_uncertainties.append(grad_map)

        self._remove_hooks()

        if len(layer_uncertainties) == 0:
            raise RuntimeError("No gradients found on hooked features.")

        uncertainty = self._combine_multi_layer(layer_uncertainties, combine_mode)
        confidence = 1.0 - uncertainty

        print("[DEBUG] depth range:", depth.min().item(), depth.max().item())
        print("[DEBUG] uncertainty range:", uncertainty.min().item(), uncertainty.max().item())
        print("[DEBUG] confidence range:", confidence.min().item(), confidence.max().item())
        return depth.detach(), uncertainty.detach(), confidence.detach()


class DepthAnythingV2Uncertainty:
    def __init__(
        self,
        checkpoint: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        hook_layers: str = "multi",
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = torch.float16 if device.startswith("cuda") else torch.float32

        self.device = device
        self.dtype = dtype

        self.processor = AutoImageProcessor.from_pretrained(checkpoint)
        self.model = AutoModelForDepthEstimation.from_pretrained(checkpoint).to(self.device)

        if self.device.startswith("cuda"):
            self.model = self.model.to(dtype=self.dtype)

        if hook_layers == "head":
            feature_modules = [self.model.head.conv1]
        elif hook_layers == "neck":
            feature_modules = [self.model.neck.convs[-1]]
        elif hook_layers == "multi":
            feature_modules = [
                self.model.neck.convs[-1],
                self.model.head.conv1,
                self.model.head.conv2,
            ]
        else:
            raise ValueError("hook_layers must be one of: head, neck, multi")

        def model_forward_fn(model: torch.nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
            outputs = model(pixel_values=pixel_values, return_dict=True)
            return outputs.predicted_depth.unsqueeze(1)  # [B,1,H,W]

        self.estimator = GradientUncertaintyEstimator(
            model=self.model,
            feature_modules=feature_modules,
            model_forward_fn=model_forward_fn,
            use_abs_grad=True,
        )

    def _to_pil(self, image: Union[Image.Image, np.ndarray, torch.Tensor]) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")

        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                image = np.stack([image] * 3, axis=-1)
            if image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)
            return Image.fromarray(image).convert("RGB")

        if torch.is_tensor(image):
            x = image.detach().cpu()
            if x.ndim == 4:
                if x.shape[0] != 1:
                    raise ValueError("Torch tensor image batch is not supported here. Pass a list instead.")
                x = x[0]
            if x.ndim == 3 and x.shape[0] in (1, 3):
                x = x.permute(1, 2, 0).numpy()
            elif x.ndim == 2:
                x = x.numpy()
            else:
                raise ValueError(f"Unsupported torch image shape: {tuple(x.shape)}")
            return self._to_pil(x)

        raise TypeError(f"Unsupported image type: {type(image)}")

    def preprocess(
        self,
        images: Union[
            Image.Image,
            np.ndarray,
            torch.Tensor,
            List[Image.Image],
            List[np.ndarray],
            List[torch.Tensor],
        ],
    ) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        """
        Returns:
            pixel_values: [B,3,H,W]
            original_sizes: list of (height, width), len=B
        """
        if isinstance(images, (list, tuple)):
            pil_images = [self._to_pil(img) for img in images]
        else:
            pil_images = [self._to_pil(images)]

        original_sizes = [(img.height, img.width) for img in pil_images]

        inputs = self.processor(images=pil_images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        if self.device.startswith("cuda"):
            pixel_values = pixel_values.to(dtype=self.dtype)

        return pixel_values, original_sizes

    def _resize_maps_per_image(
        self,
        maps: torch.Tensor,
        original_sizes: List[Tuple[int, int]],
        mode: str,
    ) -> List[torch.Tensor]:
        """
        maps: [B,1,h,w]
        return: list of [1,H_i,W_i]
        """
        resized = []
        for i, (h, w) in enumerate(original_sizes):
            m = F.interpolate(
                maps[i:i+1],
                size=(h, w),
                mode=mode,
                align_corners=False if mode in ("bilinear", "bicubic") else None,
            )
            resized.append(m[0])  # [1,H,W]
        return resized

    def __call__(
        self,
        images: Union[
            Image.Image,
            np.ndarray,
            torch.Tensor,
            List[Image.Image],
            List[np.ndarray],
            List[torch.Tensor],
        ],
        combine_mode: str = "max",
        loss_type: str = "l2",
        stop_ref_grad: bool = True,
        resize_to_original: bool = True,
        return_batched_if_same_size: bool = False,
    ):
        """
        Returns:
            if single image:
                depth, uncertainty, confidence
            if list input:
                resized=False:
                    batched tensors [B,1,h,w], [B,1,h,w], [B,1,h,w]
                resized=True:
                    default -> lists of tensors with shapes [1,H_i,W_i]
                    optional -> stacked tensors if all original sizes are same
        """
        is_list_input = isinstance(images, (list, tuple))

        pixel_values, original_sizes = self.preprocess(images)

        depth, uncertainty, confidence = self.estimator(
            pixel_values,
            combine_mode=combine_mode,
            loss_type=loss_type,
            stop_ref_grad=stop_ref_grad,
        )

        if not resize_to_original:
            if is_list_input:
                return depth, uncertainty, confidence
            return depth[0], uncertainty[0], confidence[0]

        depth_list = self._resize_maps_per_image(depth, original_sizes, mode="bicubic")
        unc_list = self._resize_maps_per_image(uncertainty, original_sizes, mode="bilinear")
        conf_list = self._resize_maps_per_image(confidence, original_sizes, mode="bilinear")

        unc_list = [u.clamp(0.0, 1.0) for u in unc_list]
        conf_list = [c.clamp(0.0, 1.0) for c in conf_list]

        if not is_list_input:
            return depth_list[0], unc_list[0], conf_list[0]

        if return_batched_if_same_size:
            same_size = len(set(original_sizes)) == 1
            if same_size:
                return torch.stack(depth_list, dim=0), torch.stack(unc_list, dim=0), torch.stack(conf_list, dim=0)

        return depth_list, unc_list, conf_list
    

if __name__ == "__main__":
    images = [
        Image.open("demo12.jpg").convert("RGB"),
        Image.open("demo14.jpg").convert("RGB"),
        Image.open("demo19.jpg").convert("RGB"),
    ]

    estimator = DepthAnythingV2Uncertainty(
        checkpoint="depth-anything/Depth-Anything-V2-Small-hf",
        hook_layers="multi",
    )

    depth_list, unc_list, conf_list = estimator(
        images,
        combine_mode="max",
        loss_type="l2",
        resize_to_original=True,
    )

    print(len(depth_list), depth_list[0].shape, depth_list[0].min().item())   # e.g. 3, [1,H,W], 0.0, 1.0
    print(len(unc_list), unc_list[0].shape, unc_list[0].mean().item())   # e.g. 3, [1,H,W], 0.0, 1.0
    print(len(conf_list), conf_list[0].shape, conf_list[0].mean().item())   # e.g. 3, [1,H,W], 0.0, 1.0