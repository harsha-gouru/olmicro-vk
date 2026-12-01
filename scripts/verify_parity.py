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
MODEL_DIR = ROOT / "models" / "olmicro-275m-base"
BIN = ROOT / "olmicro_vk"

register()
tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

prompts = [
    "The capital of France is",
    "def fibonacci(n):\n",
]

print("Loading CPU reference model (bfloat16 and float32)...")
m_bf16 = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16).eval()
m_f32 = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.float32).eval()

all_ok = True
for idx, prompt in enumerate(prompts):
    ids = tok.encode(prompt, add_special_tokens=False).ids
    ids_csv = ",".join(map(str, ids))
    out_bin = ROOT / f"parity_logits_{idx}.bin"

    subprocess.run(
        [str(BIN), "--model-dir", str(MODEL_DIR), "--shader-dir", str(ROOT / "shaders"),
         "--tokens", ids_csv, "--dump-logits", "--out-bin", str(out_bin)],
        check=True,
    )
    vk_logits = np.fromfile(out_bin, dtype=np.float32)

    inp = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        ref_bf16 = m_bf16(inp).logits[0, -1].float().numpy()
        ref_f32 = m_f32(inp).logits[0, -1].float().numpy()

    for label, ref in [("CPU bf16", ref_bf16), ("CPU f32", ref_f32)]:
        diff = np.abs(vk_logits - ref)
        cos = float(np.dot(vk_logits, ref) / (np.linalg.norm(vk_logits) * np.linalg.norm(ref)))
        top10_vk = set(np.argsort(-vk_logits)[:10].tolist())
        top10_ref = set(np.argsort(-ref)[:10].tolist())
        top1_match = int(np.argmax(vk_logits)) == int(np.argmax(ref))
        print(
            f"[Prompt {idx} vs {label}] max_abs={diff.max():.5f} mean_abs={diff.mean():.6f} "
            f"cos={cos:.8f} top1_match={top1_match} top10_overlap={len(top10_vk & top10_ref)}/10"
        )

    res = subprocess.check_output(
        [str(BIN), "--model-dir", str(MODEL_DIR), "--shader-dir", str(ROOT / "shaders"),
         "--tokens", ids_csv, "--max-new", "32", "--temp", "0.0"],
        text=True,
    )
    vk_gen = json.loads(res.strip().splitlines()[-1])["generated"]

    with torch.no_grad():
        out_ids = m_bf16.generate(inp, max_new_tokens=32, do_sample=False, use_cache=True)[0].tolist()
    ref_gen = out_ids[len(ids):]

    with torch.no_grad():
        out_ids_f32 = m_f32.generate(inp, max_new_tokens=32, do_sample=False, use_cache=True)[0].tolist()
    ref_gen_f32 = out_ids_f32[len(ids):]

    match_bf16 = sum(a == b for a, b in zip(vk_gen, ref_gen))
    match_f32 = sum(a == b for a, b in zip(vk_gen, ref_gen_f32))
    print(f"  Greedy 32-tok match vs bf16: {match_bf16}/32 | vs f32: {match_f32}/32")
    print(f"  VK  text: {repr(prompt + tok.decode(vk_gen))}")
    print(f"  REF text: {repr(prompt + tok.decode(ref_gen_f32))}")
    if match_f32 < 32 and match_bf16 < 32:
        all_ok = False

if not all_ok:
    raise SystemExit(1)
