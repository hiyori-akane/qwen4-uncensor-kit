"""実行: uv run --with torch --with safetensors --with numpy --with pytest pytest issues/181/test_merge_adapter.py -q"""
import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from merge_adapter import merge

T = "model.layers.0.out_proj"


def make(tmp_path, adapter_keys_module=T):
    src, ad = tmp_path / "src", tmp_path / "adapter"
    src.mkdir(), ad.mkdir()
    w = torch.randn(4, 6, dtype=torch.bfloat16)
    other = torch.randn(3, 3, dtype=torch.bfloat16)
    save_file({f"{T}.weight": w}, src / "a.safetensors", metadata={"format": "pt"})
    save_file({"model.ple.weight": other}, src / "b.safetensors", metadata={"format": "pt"})
    (src / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {f"{T}.weight": "a.safetensors", "model.ple.weight": "b.safetensors"}}))
    A, B = torch.randn(2, 6), torch.randn(4, 2)
    save_file({f"base_model.model.{adapter_keys_module}.lora_A.weight": A,
               f"base_model.model.{adapter_keys_module}.lora_B.weight": B}, ad / "adapter_model.safetensors")
    (ad / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4, "use_rslora": False}))
    return src, ad, w, other, A, B


def test_adds_scaled_delta_and_leaves_other_tensors(tmp_path):
    src, ad, w, other, A, B = make(tmp_path)
    changed = merge(src, ad)
    assert changed == [f"{T}.weight"]
    got = load_file(src / "a.safetensors")[f"{T}.weight"]
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, (w.float() + 2.0 * (B @ A)).to(torch.bfloat16))
    assert torch.equal(load_file(src / "b.safetensors")["model.ple.weight"], other)


def test_second_run_is_refused(tmp_path):
    src, ad, *_ = make(tmp_path)
    merge(src, ad)
    with pytest.raises(SystemExit):
        merge(src, ad)


def test_unknown_target_changes_nothing(tmp_path):
    src, ad, w, *_ = make(tmp_path, adapter_keys_module="model.layers.9.out_proj")
    with pytest.raises(SystemExit):
        merge(src, ad)
    assert torch.equal(load_file(src / "a.safetensors")[f"{T}.weight"], w)
