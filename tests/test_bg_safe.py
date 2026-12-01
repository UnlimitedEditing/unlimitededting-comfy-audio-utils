"""Tests for bg_safe with a stand-in for ComfyUI's BiRefNet loader. Run: python -I tests/test_bg_safe.py"""
import importlib.util
import os
import sys
import tempfile
import types

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp()
os.makedirs(os.path.join(TMP, "ue_bg_removal"))
open(os.path.join(TMP, "ue_bg_removal", "birefnet.safetensors"), "wb").close()
seen = {}


class FakeModel:
    def encode_image(self, image):  # left half foreground, at half resolution (forces the resize path)
        seen["sdpa_patched"] = F.scaled_dot_product_attention is not ORIG
        b, h, w, _ = image.shape
        m = torch.zeros(b, h // 2, w // 2)
        m[:, :, : w // 4] = 1
        return m


fp = types.ModuleType("folder_paths")
fp.models_dir = TMP
fp.get_full_path = lambda sub, name: None
sys.modules["folder_paths"] = fp
comfy = types.ModuleType("comfy")
bgm = types.ModuleType("comfy.bg_removal_model")
bgm.load = lambda path: (seen.__setitem__("path", path), FakeModel())[1]
sys.modules["comfy"], sys.modules["comfy.bg_removal_model"] = comfy, bgm
ORIG = F.scaled_dot_product_attention

pkg = types.ModuleType("ueau")
pkg.__path__ = [ROOT]
sys.modules["ueau"] = pkg
for name in ("cudnn_toggle", "bg_safe"):
    s = importlib.util.spec_from_file_location(f"ueau.{name}", os.path.join(ROOT, f"{name}.py"))
    mod = importlib.util.module_from_spec(s)
    sys.modules[f"ueau.{name}"] = mod
    s.loader.exec_module(mod)
node = sys.modules["ueau.bg_safe"].BackgroundToGreySafe()


def test_composite_and_restore():
    img = torch.ones(1, 64, 96, 3) * 0.9
    out, mask = node.run(img, "birefnet.safetensors", "ue_bg_removal", 0x808080)
    assert seen["path"].endswith(os.path.join("ue_bg_removal", "birefnet.safetensors"))
    assert seen["sdpa_patched"], "safe attention was not active during inference"
    assert F.scaled_dot_product_attention is ORIG, "attention not restored"
    assert out.shape == img.shape and mask.shape == (1, 64, 96)
    assert torch.allclose(out[0, 10, 5], torch.tensor([0.9, 0.9, 0.9]))           # foreground kept
    assert torch.allclose(out[0, 10, 90], torch.tensor([128 / 255] * 3), atol=1e-6)  # background -> #808080


def test_missing_model_is_a_clear_error():
    try:
        node.run(torch.zeros(1, 8, 8, 3), "nope.safetensors", "ue_bg_removal", 0)
    except FileNotFoundError as e:
        assert "nope.safetensors" in str(e)
    else:
        raise AssertionError("no error")
    assert F.scaled_dot_product_attention is ORIG


if __name__ == "__main__":
    test_composite_and_restore()
    test_missing_model_is_a_clear_error()
    print("2 tests ok")
