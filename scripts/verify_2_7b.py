#!/usr/bin/env python3
import json
import pathlib
import subprocess
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from transformers_plugin import register

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "olmicro-2.7b-base"
BIN = ROOT / "olmicro_vk"

register()
tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
prompt = "def fibonacci(n):\n"
ids = tok.encode(prompt, add_special_tokens=False).ids
ids_csv = ",".join(map(str, ids))
out_bin = ROOT / "parity_2_7b.bin"

subprocess.run(
    [str(BIN), "--model-dir", str(MODEL_DIR), "--shader-dir", str(ROOT / "shaders"),
     "--tokens", ids_csv, "--dump-logits", "--out-bin", str(out_bin)],
    check=True,
)
vk_logits = np.fromfile(out_bin, dtype=np.float32)
out_bin.unlink(missing_ok=True)

print("Loading CPU reference 2.7B (bfloat16)...")
m = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16).eval()
inp = torch.tensor([ids], dtype=torch.long)
with torch.no_grad():
    ref = m(inp).logits[0, -1].float().numpy()

diff = np.abs(vk_logits - ref)
cos = float(np.dot(vk_logits, ref) / (np.linalg.norm(vk_logits) * np.linalg.norm(ref)))
top10_vk = set(np.argsort(-vk_logits)[:10].tolist())
top10_ref = set(np.argsort(-ref)[:10].tolist())
print(
    f"[2.7B vs CPU bf16] max_abs={diff.max():.5f} mean_abs={diff.mean():.6f} "
    f"cos={cos:.8f} top1_match={int(np.argmax(vk_logits)) == int(np.argmax(ref))} "
    f"top10_overlap={len(top10_vk & top10_ref)}/10"
)

res = subprocess.check_output(
    [str(BIN), "--model-dir", str(MODEL_DIR), "--shader-dir", str(ROOT / "shaders"),
     "--tokens", ids_csv, "--max-new", "16", "--temp", "0.0"],
    text=True,
)
vk_gen = json.loads(res.strip().splitlines()[-1])["generated"]
with torch.no_grad():
    out_ids = m.generate(inp, max_new_tokens=16, do_sample=False, use_cache=True)[0].tolist()
ref_gen = out_ids[len(ids):]
match = sum(a == b for a, b in zip(vk_gen, ref_gen))
print(f"  Greedy 16-tok match vs bf16: {match}/16")
print(f"  VK  text: {repr(prompt + tok.decode(vk_gen))}")
print(f"  REF text: {repr(prompt + tok.decode(ref_gen))}")
