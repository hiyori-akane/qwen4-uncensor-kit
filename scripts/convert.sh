#!/bin/bash
# Mac で実行する。公式の重みを取得 → adapter を合成 → MLX 4bit に変換する。
#   ./convert.sh ADAPTER_DIR [作業フォルダ] [出力フォルダ]
# 公式の重み（約107GB）を取得するので、作業フォルダと出力（約30GB）に、合計 150GB 以上の空きが必要。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ADAPTER="$(cd "$1" && pwd)"
W="${2:-$HOME/work/qwen4}"
OUT="${3:-$HOME/models/Qwen4-35B-A3B-abliterated-MLX-4bit}"
mkdir -p "$W"
if [ ! -f "$W/model/ADAPTER_MERGED" ]; then
  [ -f "$W/model/model.safetensors.index.json" ] || SMOKE=0 uv run --quiet --with huggingface_hub python "$HERE/prepare_model.py" "$W/model"
  [ ! -f "$ADAPTER/SHA256SUMS" ] || (cd "$ADAPTER" && shasum -a 256 -c SHA256SUMS)
  uv run --quiet --with torch --with safetensors --with numpy python "$HERE/merge_adapter.py" "$W/model" "$ADAPTER"
fi
[ ! -d "$OUT" ] || { echo "出力先が既にあります: $OUT" >&2; exit 1; }
uv run --quiet --with "mlx-vlm==0.8.3" python -m mlx_vlm.convert --hf-path "$W/model" --mlx-path "$OUT" -q --q-bits 4
du -sh "$OUT"
