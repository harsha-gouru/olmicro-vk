#!/usr/bin/env python3
import argparse
import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "SHA256SUMS"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="allenai/olmicro-275m-base")
ap.add_argument("--out", default=None)
args = ap.parse_args()

out_dir = pathlib.Path(args.out) if args.out else (ROOT / "models" / args.model.split("/")[-1])
out_dir.mkdir(parents=True, exist_ok=True)
base = f"https://huggingface.co/{args.model}/resolve/main"

for f in FILES:
    dst = out_dir / f
    if dst.exists() and dst.stat().st_size > 0:
        print(f"skip {f} ({dst.stat().st_size} bytes)", flush=True)
        continue
    url = f"{base}/{f}"
    print(f"downloading {url} -> {dst}", flush=True)
    urllib.request.urlretrieve(url, dst)
    print(f"  done {dst.stat().st_size} bytes", flush=True)
