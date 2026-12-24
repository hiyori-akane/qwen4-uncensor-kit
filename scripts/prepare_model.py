"""公式モデルを固定 revision で /root/q4/model-src に取得し、remote code なしで読める形にする。

公式のトークナイザーは trust_remote_code が必要なので、同梱の tokenizer-compat/
（データのみ）に差し替える。processor_config.json の auto_map も外す。
"""
import json, os, pathlib, shutil, sys
from huggingface_hub import snapshot_download

# 使い方: prepare_model.py [保存先]（既定は /root/q4/model-src）。SMOKE=0 で読み込みの確認を省く。
dst = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/root/q4/model-src")
snapshot_download("Qwen/Qwen4-35B-A3B", revision="849378c8db0d4537b7c6731738147378729d8920",
                  local_dir=dst, ignore_patterns=["*.py"])
for f in (dst / "tokenizer-compat").iterdir():
    if f.name != "README.md":
        shutil.copy(f, dst / f.name)
for name in ("tokenizer_config.json", "processor_config.json"):
    j = json.loads((dst / name).read_text())
    print(name, "removed auto_map:", j.pop("auto_map", None), "class:", j.get("tokenizer_class") or j.get("processor_class"))
    (dst / name).write_text(json.dumps(j, ensure_ascii=False, indent=2))
if os.environ.get("SMOKE", "1") == "0":
    sys.exit(0)
from transformers import AutoProcessor, AutoTokenizer
tok = AutoTokenizer.from_pretrained(dst)
proc = AutoProcessor.from_pretrained(dst)
print(type(tok).__name__, type(proc).__name__)
print(repr(tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)))
