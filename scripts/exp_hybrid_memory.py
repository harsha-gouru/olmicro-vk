#!/usr/bin/env python3
import json
import pathlib
import subprocess
import time
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = str(ROOT / "olmicro_vk")
MODEL = str(ROOT / "models" / "olmicro-2.7b-base")
SHADERS = str(ROOT / "shaders")
tok = Tokenizer.from_file(str(ROOT / "models" / "olmicro-2.7b-base" / "tokenizer.json"))

FILLER_SENTENCES = [
    "In coastal observatories, automated tide gauges record sea level fluctuations every six minutes across seasonal cycles.",
    "Modern compiler pipelines lower high-level tensor expressions into tiled loops tailored to shared-memory hierarchies.",
    "Botanical archives preserve dried herbarium specimens alongside handwritten field notes on elevation and soil moisture.",
    "Asynchronous message queues decouple bursty ingestion workers from downstream indexing jobs during traffic spikes.",
    "Astronomers calibrate infrared spectrographs against known atmospheric absorption lines before measuring distant galaxies.",
    "Civic water utilities inspect pressure valves and acoustic sensors each autumn to detect subsurface main leaks early.",
    "Hardware verification teams combine randomized instruction streams with formal equivalence checks on arithmetic units.",
    "Alpine weather stations rely on heated anemometers to prevent rime ice buildup during winter windstorms.",
    "Distributed consensus protocols separate leader election from log replication to maintain availability under packet loss.",
    "Oceanographic buoys drift along subtropical gyres while transmitting salinity and upper-thermocline temperature profiles.",
    "Structural engineers evaluate bridge expansion joints using strain gauges mounted beneath primary steel girders.",
    "Library digitization projects photograph fragile bindings under diffuse lighting to avoid thermal stress on parchment.",
]

def build_haystack(target_tokens: int, secret: str = "739418"):
    prefix = "Archive Log — Facility Inspection Records.\n\n"
    needle = f"\nIMPORTANT RECORD: The secret launch code for Vault-9 is {secret}.\n\n"
    suffix = "\nSummary Note: As recorded in the important record above, the secret launch code for Vault-9 is"

    suf_ids = tok.encode(suffix, add_special_tokens=False).ids
    pre_ids = tok.encode(prefix, add_special_tokens=False).ids
    nee_ids = tok.encode(needle, add_special_tokens=False).ids

    budget = target_tokens - len(pre_ids) - len(nee_ids) - len(suf_ids)
    quarter = max(1, int(budget * 0.25))

    def fill_to(n_toks, start_idx):
        chunks = []
        cur = 0
        idx = start_idx
        while cur < n_toks:
            s = f"Entry {idx:04d}: " + FILLER_SENTENCES[idx % len(FILLER_SENTENCES)] + "\n"
            ids = tok.encode(s, add_special_tokens=False).ids
            chunks.extend(ids)
            cur += len(ids)
            idx += 1
        return chunks[:n_toks], idx

    before_ids, idx = fill_to(quarter, 1)
    after_ids, _ = fill_to(max(0, budget - len(before_ids)), idx)
    prompt_ids = pre_ids + before_ids + nee_ids + after_ids
    query_start = len(prompt_ids)
    full_ids = prompt_ids + suf_ids
    return full_ids, query_start, len(suf_ids)

def run_vk(ids, max_new=12, max_ctx=36000, extra_args=None):
    tf = ROOT / "tmp_tokens.txt"
    tf.write_text(",".join(map(str, ids)))
    cmd = [BIN, "--model-dir", MODEL, "--shader-dir", SHADERS, "--max-ctx", str(max_ctx),
           "--tokens-file", str(tf), "--max-new", str(max_new), "--temp", "0.0"]
    if extra_args:
        cmd.extend(extra_args)
    t0 = time.time()
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE)
    dt = time.time() - t0
    res = json.loads(out.strip().splitlines()[-1])
    text = tok.decode(res["generated"])
    return res, text, dt

results = {"model": "olmicro-2.7b-base", "context_sweep": [], "ablations": {}, "short_range": {}, "gdn_decay": None}

print("=== 2A: Context Length Sweep (1K -> 32K) ===")
for ctx_len in [1024, 4096, 8192, 16384, 32768]:
    ids, q_start, q_len = build_haystack(ctx_len)
    res, text, dt = run_vk(ids, max_new=12, max_ctx=36000)
    hit = "739418" in text
    row = {
        "context_tokens": len(ids),
        "needle_depth_pct": round(100.0 * 0.25, 1),
        "hit": hit,
        "generated_text": text,
        "prefill_ms": round(res["prefill_ms"], 1),
        "decode_tok_s": round(res["tok_s"], 1),
    }
    results["context_sweep"].append(row)
    print(f"  ctx={len(ids):5d} | hit={hit!s:5s} | prefill={res['prefill_ms']:7.1f}ms | text={text!r}")

print("\n=== 2B: Surgical Knockout Ablations (at 4K and 16K) ===")
for ctx_len in [4096, 16384]:
    ids, q_start, q_len = build_haystack(ctx_len)
    tests = [
        ("baseline", []),
        ("wipe_all_24_gdn", ["--wipe-gdn-at", str(q_start)]),
        ("blind_attn_win64", ["--attn-window", "64", "--attn-window-from", str(q_start)]),
        ("ablate_attn_L4", ["--ablate-attn-layer", "4"]),
        ("ablate_attn_L9", ["--ablate-attn-layer", "9"]),
        ("ablate_attn_L14", ["--ablate-attn-layer", "14"]),
        ("ablate_attn_L19", ["--ablate-attn-layer", "19"]),
        ("ablate_attn_L24", ["--ablate-attn-layer", "24"]),
        ("ablate_attn_L29", ["--ablate-attn-layer", "29"]),
    ]
    run_tests = tests if ctx_len == 4096 else tests[:3]
    ab_rows = []
    print(f"-- ctx={len(ids)} (query_start={q_start}) --")
    for name, args in run_tests:
        res, text, _ = run_vk(ids, max_new=12, max_ctx=36000, extra_args=args)
        hit = "739418" in text
        ab_rows.append({"condition": name, "hit": hit, "generated_text": text})
        print(f"  {name:20s}: hit={hit!s:5s} | {text!r}")
    results["ablations"][str(ctx_len)] = ab_rows

print("\n=== 2B-extra: Short-Range Code Fluency Ablation ===")
code_prompt = "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] =="
code_ids = tok.encode(code_prompt, add_special_tokens=False).ids
q_code = len(code_ids) - 4
for name, args in [
    ("baseline", []),
    ("wipe_all_24_gdn", ["--wipe-gdn-at", str(q_code)]),
    ("blind_attn_win4", ["--attn-window", "4", "--attn-window-from", str(q_code)]),
]:
    res, text, _ = run_vk(code_ids, max_new=24, max_ctx=4096, extra_args=args)
    results["short_range"][name] = text
    print(f"  {name:20s}: {text!r}")

print("\n=== 2C: GDN Per-Head Memory Half-Life (512 tokens) ===")
decay_text = " ".join(FILLER_SENTENCES * 4) + "\n\ndef quicksort(xs):\n    if len(xs) <= 1:\n        return xs\n    pivot = xs[len(xs) // 2]\n    return quicksort([x for x in xs if x < pivot]) + [x for x in xs if x == pivot] + quicksort([x for x in xs if x > pivot])\n"
d_ids = tok.encode(decay_text, add_special_tokens=False).ids[:512]
d_out = subprocess.check_output(
    [BIN, "--model-dir", MODEL, "--shader-dir", SHADERS, "--max-ctx", "4096",
     "--tokens", ",".join(map(str, d_ids)), "--dump-gdn-decay"],
    text=True, stderr=subprocess.PIPE,
)
decay_json = json.loads(d_out.strip().splitlines()[-1])
results["gdn_decay"] = decay_json
hls = [h for L in decay_json["layers"] for h in L["halflife_tokens"]]
print(f"  n_tokens={decay_json['n_tokens']}, layers={len(decay_json['layers'])}, heads={len(decay_json['layers'][0]['halflife_tokens'])}")
print(f"  half-life min={min(hls):.2f} tok, median={sorted(hls)[len(hls)//2]:.2f} tok, max={max(hls):.1f} tok")

(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "data" / "results_hybrid.json").write_text(json.dumps(results, indent=2))
print("Saved data/results_hybrid.json")
