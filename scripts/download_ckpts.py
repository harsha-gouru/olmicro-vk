#!/usr/bin/env python3
import pathlib, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
BRANCHES = [
    "stage1-step0000000",
    "stage1-step0005000",
    "stage1-step0020000",
    "stage1-step0060000",
    "stage1-step0161186",
    "stage2-step0038147",
]
BASE_TOK = ROOT / "models" / "olmicro-275m-base" / "tokenizer.json"

for br in BRANCHES:
    d = ROOT / "models" / "ckpts" / br
    d.mkdir(parents=True, exist_ok=True)
    for fn in ["config.json", "model.safetensors"]:
        dst = d / fn
        if dst.exists() and dst.stat().st_size > 0:
            print(f"skip {br}/{fn}", flush=True)
            continue
        url = f"https://huggingface.co/allenai/olmicro-275m-base/resolve/{br}/{fn}"
        print(f"downloading {br}/{fn}...", flush=True)
        urllib.request.urlretrieve(url, dst)
        print(f"  done {dst.stat().st_size} bytes", flush=True)
    tok_link = d / "tokenizer.json"
    if not tok_link.exists():
        tok_link.symlink_to(BASE_TOK)
