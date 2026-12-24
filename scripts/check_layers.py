"""全層で認識されるモジュールと、4bit 化されていない大きな重みを出力する。"""
import collections, os, sys
os.environ.setdefault("OATHBURN_CONFIG_FILE", "/root/q4/config.toml")
sys.argv = ["oathburn"]

import torch
import ple_cpu  # noqa: F401
from oathburn.config import Settings
from oathburn.model import Model

model = Model(Settings())
names = {id(m): n for n, m in model.model.named_modules()}
seen = collections.Counter()
for i in range(len(model.get_layers())):
    modules = model.get_layer_modules(i)
    found = {c: sorted({names[id(m)].split(f"layers.{i}.", 1)[-1] for m in ms}) for c, ms in modules.items()}
    for component, ns in found.items():
        seen[component] += 1
    print(i, {c: (len(ns), ns[:2], ns[-1]) for c, ns in found.items()})
print("layers with component:", dict(seen), "of", len(model.get_layers()))
big = [(n, tuple(p.shape), str(p.dtype)) for n, p in model.model.named_parameters()
       if p.numel() > 5_000_000 and p.dtype != torch.uint8]
print("large non-4bit params:", len(big))
for row in big[:40]:
    print(row)
out = model.model.generate(**model.tokenizer("The capital of Japan is", return_tensors="pt").to(0), max_new_tokens=12, do_sample=False)
print("generate:", repr(model.tokenizer.decode(out[0])))
for d in range(torch.cuda.device_count()):
    print("VRAM GB:", torch.cuda.memory_allocated(d) / 1e9, "peak", torch.cuda.max_memory_allocated(d) / 1e9)
print("devices:", collections.Counter(str(p.device) for p in model.model.parameters()))
