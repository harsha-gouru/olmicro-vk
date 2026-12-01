#!/usr/bin/env python3
import json
import pathlib
import subprocess
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = str(ROOT / "olmicro_vk")
TARGET = str(ROOT / "models" / "olmicro-2.7b-base")
DRAFT = str(ROOT / "models" / "olmicro-275m-base")
SHADERS = str(ROOT / "shaders")

tok = Tokenizer.from_file(str(ROOT / "models" / "olmicro-2.7b-base" / "tokenizer.json"))
prompts = [
    "def fibonacci(n):\n",
    "In GPU performance engineering, the roofline model relates",
    "To prove that there are infinitely many prime numbers, suppose",
]

all_ok = True
for idx, p in enumerate(prompts):
    ids = tok.encode(p, add_special_tokens=False).ids
    csv = ",".join(map(str, ids))

    r_base = json.loads(subprocess.check_output(
        [BIN, "--model-dir", TARGET, "--shader-dir", SHADERS, "--max-ctx", "8192",
         "--tokens", csv, "--max-new", "128", "--temp", "0.0"],
        text=True,
    ).strip().splitlines()[-1])

    r_spec = json.loads(subprocess.check_output(
        [BIN, "--model-dir", TARGET, "--draft-dir", DRAFT, "--spec-k", "5", "--shader-dir", SHADERS,
         "--max-ctx", "8192", "--tokens", csv, "--max-new", "128", "--temp", "0.0"],
        text=True,
    ).strip().splitlines()[-1])

    g0 = r_base["generated"]
    g1 = r_spec["generated"]
    matches = sum(a == b for a, b in zip(g0, g1))
    first_diff = next((i for i, (a, b) in enumerate(zip(g0, g1)) if a != b), None)
    print(f"[Prompt {idx}] exact={matches}/{len(g0)} first_diff={first_diff} base={r_base['tok_s']:.1f} tok/s | spec(k=5)={r_spec['tok_s']:.1f} tok/s (acc={r_spec['accepted']}/{r_spec['drafted']}, {r_spec['accepted']/max(1,r_spec['rounds']):.2f}/5)")
    if matches != len(g0) or len(g0) != len(g1):
        all_ok = False
        print("  BASE:", repr(tok.decode(g0[:40])))
        print("  SPEC:", repr(tok.decode(g1[:40])))

if not all_ok:
    raise SystemExit(1)
print("ALL 3 PROMPTS 128/128 LOSSLESS MATCH!")
