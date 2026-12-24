#!/bin/bash
# Vast のインスタンス内で実行する（venv は /root/q4/venv）。主要な版は固定する。
# qwen4_moe は transformers 5.26.0 からで、oathburn の huggingface-hub~=1.33 と両立しないため、
# oathburn は --no-deps で入れ、依存は pyproject.toml の指定に合わせて別に入れる。
set -euo pipefail
mkdir -p /root/q4
command -v git >/dev/null && python3 -c "import venv, ensurepip" 2>/dev/null ||
  { apt-get update -qq && apt-get install -y -qq git python3-venv rsync >/dev/null; }
python3 -c 'import sys; assert sys.version_info >= (3, 11), sys.version'
python3 -m venv /root/q4/venv
. /root/q4/venv/bin/activate
pip install -q --upgrade pip
pip install -q "torch==2.14.1" torchvision
COMMIT=3645899b12306eeb78dfdac7bf4e0cfb25457e3d
pip install -q "transformers[kernels]==5.26.0" "accelerate~=1.15" "bitsandbytes~=0.50" "datasets~=5.0" \
  "peft~=0.21" "immutabledict~=4.3" "ipython~=8.39" "langdetect~=1.0" "lm-eval[hf]~=0.4" "numpy~=2.2"
curl -sL "https://raw.githubusercontent.com/Oathbreaker-AI/oathburn/$COMMIT/pyproject.toml" |
  python -c 'import sys,tomllib;d=tomllib.loads(sys.stdin.read())["project"]["dependencies"];print("\n".join(x for x in d if not x.startswith(("transformers","huggingface-hub","torch"))))' > /root/q4/req.txt
pip install -q -r /root/q4/req.txt
pip install -q --no-deps "git+https://github.com/Oathbreaker-AI/oathburn@$COMMIT"
pip list 2>/dev/null | grep -iE '^(oathburn|transformers|huggingface.hub|bitsandbytes|torch|peft|accelerate) '
python -c 'import oathburn.main, transformers.models.qwen4_moe; print("import OK")'
