"""UE_BackgroundToGreySafe: remove an image's background with ComfyUI's own BiRefNet code and put the subject on a flat colour.

Why (2026-12-01, trisulero-all character replace): with the core `LoadBackgroundRemovalModel` + `RemoveBackground` nodes in a
graph, jobs on torch cu130 runners die silently at startup even when a lazy switch never reaches them (KI-007 sec 61, root cause
unknown). This node calls the same code (`comfy.bg_removal_model.load` + `encode_image`, same birefnet.safetensors) but:
  * is a different node type with a plain STRING model name (no core node, no folder-list combo in the graph),
  * reads the weights from any models sub-folder you stage them in (default `ue_bg_removal/`),
  * runs with the cuDNN SDPA backend off and plain softmax attention for short sequences (the patch from cudnn_toggle.py
    that fixed Stable Audio 3 on cu130), restored afterwards,
  * composites the subject onto a flat colour itself (default #808080, the character-swap LoRA's reference format).
Outputs the composite IMAGE and the foreground MASK."""
import os

import torch
import torch.nn.functional as F


def _find(model_name, folder):
    import folder_paths
    for sub in (folder, "background_removal"):
        try:
            p = folder_paths.get_full_path(sub, model_name)
            if p:
                return p
        except Exception:
            pass
        p = os.path.join(folder_paths.models_dir, sub, model_name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"UE_BackgroundToGreySafe: {model_name} not found in models/{folder} or models/background_removal")


class BackgroundToGreySafe:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "model_name": ("STRING", {"default": "birefnet.safetensors"}),
            "model_folder": ("STRING", {"default": "ue_bg_removal"}),
            "color": ("INT", {"default": 0x808080, "min": 0, "max": 0xFFFFFF}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "run"
    CATEGORY = "image/background removal"

    def run(self, image, model_name, model_folder, color):
        from comfy.bg_removal_model import load
        try:
            from .cudnn_toggle import _ORIG_SDPA, _math_sdpa
        except Exception:  # loaded outside the package (tests)
            _ORIG_SDPA, _math_sdpa = F.scaled_dot_product_attention, None
        path = _find(model_name, model_folder)
        prev_flag = None
        try:
            try:
                prev_flag = torch.backends.cuda.cudnn_sdp_enabled()
                torch.backends.cuda.enable_cudnn_sdp(False)
            except Exception:
                pass
            if _math_sdpa is not None:
                F.scaled_dot_product_attention = _math_sdpa
            model = load(path)
            if model is None:
                raise RuntimeError(f"UE_BackgroundToGreySafe: {path} is not a background removal model")
            mask = model.encode_image(image)
        finally:
            F.scaled_dot_product_attention = _ORIG_SDPA
            if prev_flag is not None:
                try:
                    torch.backends.cuda.enable_cudnn_sdp(prev_flag)
                except Exception:
                    pass
        mask = mask.float().to(image.device)
        if mask.dim() == 2:
            mask = mask[None]
        if mask.shape[-2:] != image.shape[1:3]:
            mask = F.interpolate(mask[:, None], size=image.shape[1:3], mode="bilinear", align_corners=False)[:, 0]
        mask = mask.clamp(0, 1)
        rgb = torch.tensor([(color >> 16) & 255, (color >> 8) & 255, color & 255], dtype=image.dtype, device=image.device) / 255.0
        m = mask[..., None]
        out = image[..., :3] * m + rgb * (1 - m)
        print(f"[UE_BackgroundToGreySafe] {os.path.basename(path)}: foreground {100 * float((mask > 0.5).float().mean()):.0f}% of "
              f"{image.shape[2]}x{image.shape[1]}, cuDNN SDPA off during inference")
        return (out, mask)


NODE_CLASS_MAPPINGS = {"UE_BackgroundToGreySafe": BackgroundToGreySafe}
NODE_DISPLAY_NAME_MAPPINGS = {"UE_BackgroundToGreySafe": "Image - Background to grey (BiRefNet, cu130-safe)"}
