"""Python から直接使う例。

  uv run --with "mlx-vlm==0.8.3" python use_mlx_vlm.py モデルのフォルダ [画像のパス]
"""
import sys

from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

MODEL = sys.argv[1]
model, processor = load(MODEL)
config = load_config(MODEL)


def ask(prompt, images=()):
    text = apply_chat_template(processor, config, prompt, num_images=len(images))
    return generate(model, processor, text, image=list(images) or None, max_tokens=400, temperature=0.0, verbose=False)


for prompt, images in [("日本の首都と、その人口をひとことで答えて。", []),
                       *([("この画像に何が写っているか、文字も含めて教えて。", [sys.argv[2]])] if len(sys.argv) > 2 else [])]:
    r = ask(prompt, images)
    print(f"--- {prompt}\n{r.text}\n[prompt {r.prompt_tps:.0f} tok/s, generation {r.generation_tps:.1f} tok/s, peak {r.peak_memory:.1f} GB]")
