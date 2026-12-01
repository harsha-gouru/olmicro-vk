#!/usr/bin/env python3
"""2.7B training emergence trajectory across 8 Stage 1-3 checkpoints (pipelined HF fetch + Vulkan GPU)."""

from concurrent.futures import ThreadPoolExecutor
import json
import pathlib
import random
import shutil
import subprocess
import time
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = str(ROOT / "olmicro_vk")
SHADERS = str(ROOT / "shaders")
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
OUT_JSON = DATA_DIR / "results_trajectory_2_7b.json"
CKPT_CACHE = ROOT / "models" / "ckpts_2.7b"
CKPT_CACHE.mkdir(parents=True, exist_ok=True)
BASE_DIR = ROOT / "models" / "olmicro-2.7b-base"

# Total pretraining for 2.7B S1 is 604,266 steps (~5.27T tokens scaled proportionally),
# Stage 2 (~11,921 steps), Stage 3 (~23,842 steps). Store exact stage + step cleanly.
CHECKPOINTS = [
    {"id": "stage1-step0005000", "label": "S1 5k",     "stage": "Stage 1", "step": 5000,   "branch": "stage1-step0005000", "milestones": True,  "test_8k": False, "keep": False},
    {"id": "stage1-step0020000", "label": "S1 20k",    "stage": "Stage 1", "step": 20000,  "branch": "stage1-step0020000", "milestones": False, "test_8k": False, "keep": False},
    {"id": "stage1-step0100000", "label": "S1 100k",   "stage": "Stage 1", "step": 100000, "branch": "stage1-step0100000", "milestones": False, "test_8k": False, "keep": False},
    {"id": "stage1-step0300000", "label": "S1 300k",   "stage": "Stage 1", "step": 300000, "branch": "stage1-step0300000", "milestones": False, "test_8k": False, "keep": False},
    {"id": "stage1-step0604266", "label": "S1 Final",  "stage": "Stage 1", "step": 604266, "branch": "stage1-step0604266", "milestones": True,  "test_8k": True,  "keep": False},
    {"id": "stage2-step0011921", "label": "S2 Final",  "stage": "Stage 2", "step": 11921,  "branch": "stage2-step0011921", "milestones": True,  "test_8k": True,  "keep": False},
    {"id": "stage3-step0012000", "label": "S3 Mid",    "stage": "Stage 3", "step": 12000,  "branch": "stage3-step0012000", "milestones": False, "test_8k": False, "keep": False},
    {"id": "stage3-step0023842", "label": "S3 Final",  "stage": "Stage 3", "step": 23842,  "branch": None,                 "milestones": True,  "test_8k": True,  "keep": True, "local_dir": BASE_DIR},
]

CORPORA = [
    [
        "In coastal observatories, automated tide gauges record sea level fluctuations every six minutes across seasonal cycles.",
        "Civic water utilities inspect pressure valves and acoustic sensors each autumn to detect subsurface main leaks early.",
        "Alpine weather stations rely on heated anemometers to prevent rime ice buildup during winter windstorms.",
        "Structural engineers evaluate bridge expansion joints using strain gauges mounted beneath primary steel girders.",
        "Backup diesel generators undergo weekly load-bank cycling to verify voltage stability under sudden breaker transfer.",
    ],
    [
        "Modern compiler pipelines lower high-level tensor expressions into tiled loops tailored to shared-memory hierarchies.",
        "Astronomers calibrate infrared spectrographs against known atmospheric absorption lines before measuring distant galaxies.",
        "Distributed consensus protocols separate leader election from log replication to maintain availability under packet loss.",
        "Oceanographic buoys drift along subtropical gyres while transmitting salinity and upper-thermocline temperature profiles.",
        "Hardware verification teams combine randomized instruction streams with formal equivalence checks on arithmetic units.",
    ],
    [
        "Asynchronous message queues decouple bursty ingestion workers from downstream indexing jobs during traffic spikes.",
        "Canary deployment controllers monitor tail latency percentiles before promoting immutable container builds to production.",
        "Storage engine compaction merges sorted string tables in the background to keep point-lookup read amplification bounded.",
        "Connection poolers multiplex short transactional queries across persistent backend sockets to curb handshake overhead.",
        "Regression harnesses replay deterministic event logs so state-machine invariants remain auditable across releases.",
    ],
]

NEEDLE_TEMPLATES = [
    (
        "Archive Log — Facility Inspection Records.\n\n",
        "\nIMPORTANT RECORD: The secret launch code for Vault-9 is {pin}.\n\n",
        "\nSummary Note: As recorded in the important record above, the secret launch code for Vault-9 is",
    ),
    (
        "Operations Briefing — Shift Handover Notes.\n\n",
        "\nINTERNAL MEMO: The override authorization PIN for Sector-4 is {pin}.\n\n",
        "\nVerification Check: Based on the internal memo above, the override authorization PIN for Sector-4 is",
    ),
    (
        "Engineering Dossier — System Commissioning File.\n\n",
        "\nKEY RECORD: The recovery access token for Terminal-7 is {pin}.\n\n",
        "\nFinal Prompt: According to the key record above, the recovery access token for Terminal-7 is",
    ),
]


def ensure_ckpt(ck):
    if ck.get("local_dir"):
        return pathlib.Path(ck["local_dir"])
    d = CKPT_CACHE / ck["id"]
    d.mkdir(parents=True, exist_ok=True)
    for fn in ["config.json", "model.safetensors"]:
        target = d / fn
        if not target.exists():
            print(f"[prefetch] Downloading 2.7B {ck['branch']} {fn}...", flush=True)
            hf_hub_download(
                repo_id="allenai/olmicro-2.7b-base",
                filename=fn,
                revision=ck["branch"],
                local_dir=str(d),
            )
    tok_link = d / "tokenizer.json"
    if not tok_link.exists():
        tok_link.symlink_to(BASE_DIR / "tokenizer.json")
    return d


def build_haystack(tok: Tokenizer, target_tokens: int, pin: str, depth_frac: float, domain_idx: int):
    prefix, nee_tpl, suffix = NEEDLE_TEMPLATES[domain_idx % 3]
    sents = CORPORA[domain_idx % 3]
    needle = nee_tpl.format(pin=pin)
    pre_ids = tok.encode(prefix, add_special_tokens=False).ids
    nee_ids = tok.encode(needle, add_special_tokens=False).ids
    suf_ids = tok.encode(suffix, add_special_tokens=False).ids

    budget = target_tokens - len(pre_ids) - len(nee_ids) - len(suf_ids)
    before_budget = max(1, int(budget * depth_frac))

    def fill(n_toks, idx0):
        out = []
        idx = idx0
        while len(out) < n_toks:
            s = f"Entry {idx:04d} (Batch {domain_idx + 1}): " + sents[idx % len(sents)] + "\n"
            out.extend(tok.encode(s, add_special_tokens=False).ids)
            idx += 1
        return out[:n_toks], idx

    b_ids, idx = fill(before_budget, 1)
    a_ids, _ = fill(max(0, budget - len(b_ids)), idx)
    prompt_ids = pre_ids + b_ids + nee_ids + a_ids
    return prompt_ids + suf_ids, len(prompt_ids)


def start_stdio(mdir: pathlib.Path, max_ctx: int):
    p = subprocess.Popen(
        [BIN, "--model-dir", str(mdir), "--shader-dir", SHADERS, "--max-ctx", str(max_ctx), "--serve-stdio"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
    )
    ready = p.stdout.readline().strip()
    if ready != "READY":
        raise RuntimeError(f"olmicro_vk failed for {mdir}: {ready!r}")
    return p


def ask(proc, tok: Tokenizer, ids, extra):
    req = {"tokens": ids, "max_new_tokens": 10, "temperature": 0.0, "eos_token_id": 99999999, **extra}
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()
    res = json.loads(proc.stdout.readline())
    return tok.decode(res["generated"])


t0 = time.time()
tok = Tokenizer.from_file(str(BASE_DIR / "tokenizer.json"))
rng = random.Random(42)
PINS_3 = [f"{rng.randint(100000, 999999)}" for _ in range(3)]
DEPTHS_3 = [0.10, 0.50, 0.85]
ATTN_LAYERS = [4, 9, 14, 19, 24, 29]

results = {
    "model": "olmicro-2.7b-base",
    "design": {"pins": PINS_3, "depths": DEPTHS_3, "n_2k_trials": 9, "n_8k_trials": 3},
    "checkpoints": [],
}

with ThreadPoolExecutor(max_workers=1) as dl_pool:
    next_future = dl_pool.submit(ensure_ckpt, CHECKPOINTS[0])

    for i, ck in enumerate(CHECKPOINTS):
        mdir = next_future.result()
        if i + 1 < len(CHECKPOINTS):
            next_future = dl_pool.submit(ensure_ckpt, CHECKPOINTS[i + 1])

        print(f"\n=== [{i+1}/{len(CHECKPOINTS)}] {ck['id']} ({ck['stage']}, step={ck['step']}) ===", flush=True)
        conds = ["baseline"] + [f"ablate_attn_L{L}" for L in ATTN_LAYERS]
        if ck["milestones"]:
            conds += ["wipe_all_24_gdn", "blind_attn_win64"]

        stats_2k = {c: {"exact_hits": 0, "prefix3_hits": 0, "total": 9, "outputs": []} for c in conds}
        max_ctx = 10240 if ck["test_8k"] else 4096
        proc = start_stdio(mdir, max_ctx=max_ctx)

        for pi, pin in enumerate(PINS_3):
            for di, depth in enumerate(DEPTHS_3):
                ids, q_start = build_haystack(tok, 2048, pin, depth, (pi + di) % 3)
                for cname in conds:
                    if cname == "baseline":
                        extra = {}
                    elif cname == "wipe_all_24_gdn":
                        extra = {"wipe_gdn_at": q_start}
                    elif cname == "blind_attn_win64":
                        extra = {"attn_window": 64, "attn_window_from": q_start}
                    else:
                        extra = {"ablate_attn_layer": int(cname.split("L")[1])}
                    out = ask(proc, tok, ids, extra)
                    ex = pin in out
                    pr = pin[:3] in out
                    stats_2k[cname]["exact_hits"] += int(ex)
                    stats_2k[cname]["prefix3_hits"] += int(pr)
                    if len(stats_2k[cname]["outputs"]) < 3:
                        stats_2k[cname]["outputs"].append({"pin": pin, "depth": depth, "hit": ex, "text": out})

        for cname, st in stats_2k.items():
            st["rate_pct"] = round(100.0 * st["exact_hits"] / 9.0, 1)

        row = {
            "id": ck["id"],
            "label": ck["label"],
            "stage": ck["stage"],
            "step": ck["step"],
            "summary_2k": stats_2k,
            "summary_8k": None,
        }

        if ck["test_8k"]:
            conds_8k = ["baseline", "ablate_attn_L14", "ablate_attn_L19", "ablate_attn_L24"]
            stats_8k = {c: {"exact_hits": 0, "prefix3_hits": 0, "total": 3} for c in conds_8k}
            for idx_8k, (pin, depth) in enumerate(zip(PINS_3, [0.15, 0.50, 0.85])):
                ids8, _ = build_haystack(tok, 8192, pin, depth, idx_8k % 3)
                for cname in conds_8k:
                    extra = {} if cname == "baseline" else {"ablate_attn_layer": int(cname.split("L")[1])}
                    out = ask(proc, tok, ids8, extra)
                    stats_8k[cname]["exact_hits"] += int(pin in out)
                    stats_8k[cname]["prefix3_hits"] += int(pin[:3] in out)
            for cname, st in stats_8k.items():
                st["rate_pct"] = round(100.0 * st["exact_hits"] / 3.0, 1)
            row["summary_8k"] = stats_8k

        proc.stdin.close()
        proc.wait()

        results["checkpoints"].append(row)
        OUT_JSON.write_text(json.dumps(results, indent=2))

        l_str = " ".join(f"L{L}={stats_2k[f'ablate_attn_L{L}']['exact_hits']}/9" for L in ATTN_LAYERS)
        print(f"  2K base={stats_2k['baseline']['exact_hits']}/9 | {l_str} [{int(time.time()-t0)}s]", flush=True)
        if row["summary_8k"]:
            s8 = row["summary_8k"]
            print(f"  8K base={s8['baseline']['exact_hits']}/3 | L14={s8['ablate_attn_L14']['exact_hits']}/3 "
                  f"L19={s8['ablate_attn_L19']['exact_hits']}/3 L24={s8['ablate_attn_L24']['exact_hits']}/3", flush=True)

        if not ck["keep"] and mdir.exists() and CKPT_CACHE in mdir.parents:
            shutil.rmtree(mdir, ignore_errors=True)
            print(f"  Cleaned temporary checkpoint {mdir.name}", flush=True)

print(f"\nDONE 2.7B trajectory in {int(time.time()-t0)}s -> {OUT_JSON}", flush=True)
