"""LoRA adapter を、公式の重み（固定 revision の snapshot）にその場で合成する。

使い方: merge_adapter.py MODEL_DIR ADAPTER_DIR
W' = W + (lora_alpha / r) * B @ A。対象を含む shard だけを書き換える。
二重の合成を防ぐため、完了すると MODEL_DIR/ADAPTER_MERGED を作る。
"""
import json
import math
import os
import pathlib
import sys

from safetensors import safe_open
from safetensors.torch import load_file, save_file

PREFIX = "base_model.model."


def merge(model_dir, adapter_dir):
    model_dir, adapter_dir = pathlib.Path(model_dir), pathlib.Path(adapter_dir)
    marker = model_dir / "ADAPTER_MERGED"
    if marker.exists():
        sys.exit(f"合成済みです: {marker}")
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    if config.get("rank_pattern") or config.get("alpha_pattern") or config.get("use_dora"):
        sys.exit("未対応の adapter 設定です")
    r, alpha = config["r"], config["lora_alpha"]
    scale = alpha / (math.sqrt(r) if config.get("use_rslora") else r)
    adapter = load_file(adapter_dir / "adapter_model.safetensors")
    targets = {}
    for key in adapter:
        if not (key.startswith(PREFIX) and key.endswith((".lora_A.weight", ".lora_B.weight"))):
            sys.exit(f"未対応のキーです: {key}")
        module = key[len(PREFIX):].rsplit(".", 2)[0]
        targets[f"{module}.weight"] = key.rsplit(".", 2)[0]
    weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    missing = sorted(set(targets) - set(weight_map))
    if missing:
        sys.exit(f"モデルにない重みです: {missing[:3]}（{len(missing)} 件）")

    shards = {}
    for name, stem in targets.items():
        if adapter[f"{stem}.lora_B.weight"].count_nonzero():
            shards.setdefault(weight_map[name], []).append(name)
    changed = []
    for shard, names in sorted(shards.items()):
        path = model_dir / shard
        with safe_open(path, framework="pt") as f:
            metadata = f.metadata()
        tensors = load_file(path)
        for name in names:
            stem = targets[name]
            delta = adapter[f"{stem}.lora_B.weight"].float() @ adapter[f"{stem}.lora_A.weight"].float()
            w = tensors[name]
            tensors[name] = (w.float() + scale * delta).to(w.dtype)
            changed.append(name)
        tmp = path.with_suffix(".tmp")
        save_file(tensors, tmp, metadata=metadata)
        del tensors
        os.replace(tmp, path)  # symlink の場合も、実体ではなくリンクを置き換える
    marker.write_text("\n".join(sorted(changed)) + "\n")
    return sorted(changed)


if __name__ == "__main__":
    print(f"{len(merge(sys.argv[1], sys.argv[2]))} 個の重みを書き換えました")
