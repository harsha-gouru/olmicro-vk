#!/usr/bin/env python3
"""Cross-scale (275M..2.7B) & 275M-checkpoint Full-Attention ablation study."""

import json
import pathlib
import random
import subprocess
import time
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = str(ROOT / "olmicro_vk")
SHADERS = str(ROOT / "shaders")
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
OUT_JSON = DATA_DIR / "results_cross_scale.json"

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

SCALES = [
    {"name": "275M", "repo": "allenai/olmicro-275m-base", "dir": ROOT / "models" / "olmicro-275m-base"},
    {"name": "450M", "repo": "allenai/olmicro-450m-base", "dir": ROOT / "models" / "olmicro-450m-base"},
    {"name": "810M", "repo": "allenai/olmicro-810m-base", "dir": ROOT / "models" / "olmicro-810m-base"},
    {"name": "1.4B", "repo": "allenai/olmicro-1.4b-base", "dir": ROOT / "models" / "olmicro-1.4b-base"},
]

CKPTS_275M = [
    {"id": "stage1-step0000000", "label": "Step 0", "tokens_b": 0.0, "dir": ROOT / "models/ckpts/stage1-step0000000"},
    {"id": "stage1-step0005000", "label": "S1 5k", "tokens_b": 13.1, "dir": ROOT / "models/ckpts/stage1-step0005000"},
    {"id": "stage1-step0020000", "label": "S1 20k", "tokens_b": 52.4, "dir": ROOT / "models/ckpts/stage1-step0020000"},
    {"id": "stage1-step0060000", "label": "S1 60k", "tokens_b": 157.3, "dir": ROOT / "models/ckpts/stage1-step0060000"},
    {"id": "stage1-step0161186", "label": "S1 Final", "tokens_b": 422.5, "dir": ROOT / "models/ckpts/stage1-step0161186"},
    {"id": "stage2-step0038147", "label": "S2 Mid", "tokens_b": 522.5, "dir": ROOT / "models/ckpts/stage2-step0038147"},
    {"id": "stage3-step0047684", "label": "S3 64K", "tokens_b": 622.5, "dir": ROOT / "models/olmicro-275m-base"},
]


def ensure_model(repo: str, out_dir: pathlib.Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ["config.json", "model.safetensors", "tokenizer.json"]:
        p = out_dir / fn
        if not p.exists():
            print(f"Downloading {repo}/{fn} -> {p}", flush=True)
            hf_hub_download(repo_id=repo, filename=fn, local_dir=str(out_dir))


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


def start_stdio(mdir: pathlib.Path, max_ctx: int = 8192):
    p = subprocess.Popen(
        [BIN, "--model-dir", str(mdir), "--shader-dir", SHADERS, "--max-ctx", str(max_ctx), "--serve-stdio"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
    )
    ready = p.stdout.readline().strip()
    if ready != "READY":
        raise RuntimeError(f"olmicro_vk serve-stdio failed for {mdir}: {ready!r}")
    return p


def ask(proc, tok: Tokenizer, ids, extra):
    req = {"tokens": ids, "max_new_tokens": 10, "temperature": 0.0, "eos_token_id": 99999999, **extra}
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()
    res = json.loads(proc.stdout.readline())
    return tok.decode(res["generated"])


t0 = time.time()
rng = random.Random(42)
PINS_5 = [f"{rng.randint(100000, 999999)}" for _ in range(5)]
DEPTHS_3 = [0.10, 0.50, 0.85]

results = {
    "design": {"pins": PINS_5, "depths": DEPTHS_3, "n_trials_per_scale": 15, "ctx_scales": 4096, "ctx_275m_ckpts": 2048},
    "scales": {},
    "ckpts_275m": [],
}

print("=== Ensuring 450M, 810M, 1.4B weights ===", flush=True)
for sc in SCALES:
    ensure_model(sc["repo"], sc["dir"])

tok = Tokenizer.from_file(str(ROOT / "models" / "olmicro-2.7b-base" / "tokenizer.json"))

print("\n=== Part 1: Cross-Scale Full-Attention Knockout Sweep (N=15 at 4K) ===", flush=True)
for sc in SCALES:
    cfg = json.loads((sc["dir"] / "config.json").read_text())
    lt = cfg["layer_types"]
    n_layers = len(lt)
    attn_layers = [i for i, t in enumerate(lt) if t == "full_attention"]
    conds = ["baseline", "wipe_all_gdn", "blind_attn_win64"] + [f"ablate_attn_L{L}" for L in attn_layers]
    stats = {c: {"exact_hits": 0, "prefix3_hits": 0, "total": 15, "by_depth": {str(d): 0 for d in DEPTHS_3}} for c in conds}

    proc = start_stdio(sc["dir"], max_ctx=8192)
    trial_num = 0
    for pi, pin in enumerate(PINS_5):
        for di, depth in enumerate(DEPTHS_3):
            trial_num += 1
            ids, q_start = build_haystack(tok, 4096, pin, depth, (pi + di) % 3)
            for cname in conds:
                if cname == "baseline":
                    extra = {}
                elif cname == "wipe_all_gdn":
                    extra = {"wipe_gdn_at": q_start}
                elif cname == "blind_attn_win64":
                    extra = {"attn_window": 64, "attn_window_from": q_start}
                else:
                    extra = {"ablate_attn_layer": int(cname.split("L")[1])}
                out = ask(proc, tok, ids, extra)
                ex = pin in out
                pr = pin[:3] in out
                stats[cname]["exact_hits"] += int(ex)
                stats[cname]["prefix3_hits"] += int(pr)
                stats[cname]["by_depth"][str(depth)] += int(ex)
    proc.stdin.close()
    proc.wait()

    for cname, st in stats.items():
        st["rate_pct"] = round(100.0 * st["exact_hits"] / 15.0, 1)

    results["scales"][sc["name"]] = {
        "n_layers": n_layers,
        "hidden_size": cfg["hidden_size"],
        "full_attn_layers": attn_layers,
        "rel_depths": [round(L / n_layers, 3) for L in attn_layers],
        "summary": stats,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    layer_str = " ".join(f"L{L}={stats[f'ablate_attn_L{L}']['exact_hits']}/15" for L in attn_layers)
    print(f"  {sc['name']:4s} (L={n_layers:2d}, attn={attn_layers}): base={stats['baseline']['exact_hits']}/15 "
          f"wipeGDN={stats['wipe_all_gdn']['exact_hits']}/15 blindA={stats['blind_attn_win64']['exact_hits']}/15 | {layer_str} [{int(time.time()-t0)}s]", flush=True)

# Merge verified 2.7B N=30 summary from data/results_hybrid.json
hyb = json.loads((DATA_DIR / "results_hybrid.json").read_text())
hyb_s4k = hyb["ablations_4k"]["summary"]
results["scales"]["2.7B"] = {
    "n_layers": 30,
    "hidden_size": 2560,
    "full_attn_layers": [4, 9, 14, 19, 24, 29],
    "rel_depths": [round(L / 30, 3) for L in [4, 9, 14, 19, 24, 29]],
    "summary": {
        "baseline": hyb_s4k["baseline"],
        "wipe_all_gdn": hyb_s4k["wipe_all_24_gdn"],
        "blind_attn_win64": hyb_s4k["blind_attn_win64"],
        **{f"ablate_attn_L{L}": hyb_s4k[f"ablate_attn_L{L}"] for L in [4, 9, 14, 19, 24, 29]},
    },
    "note": "Copied from data/results_hybrid.json (N=30 at 4K)",
}
OUT_JSON.write_text(json.dumps(results, indent=2))

print("\n=== Part 2: Olmicro-275M 7-Checkpoint L4 vs L9 Trajectory (N=15 at 2K) ===", flush=True)
for ck in CKPTS_275M:
    conds = ["baseline", "ablate_attn_L4", "ablate_attn_L9"]
    stats = {c: {"exact_hits": 0, "prefix3_hits": 0, "total": 15} for c in conds}
    proc = start_stdio(ck["dir"], max_ctx=4096)
    for pi, pin in enumerate(PINS_5):
        for di, depth in enumerate(DEPTHS_3):
            ids, _ = build_haystack(tok, 2048, pin, depth, (pi + di) % 3)
            for cname in conds:
                extra = {} if cname == "baseline" else {"ablate_attn_layer": int(cname.split("L")[1])}
                out = ask(proc, tok, ids, extra)
                stats[cname]["exact_hits"] += int(pin in out)
                stats[cname]["prefix3_hits"] += int(pin[:3] in out)
    proc.stdin.close()
    proc.wait()
    for c in conds:
        stats[c]["rate_pct"] = round(100.0 * stats[c]["exact_hits"] / 15.0, 1)
    results["ckpts_275m"].append({
        "id": ck["id"], "label": ck["label"], "tokens_b": ck["tokens_b"], "summary": stats,
    })
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"  275M {ck['label']:9s} ({ck['tokens_b']:5.1f}B): base={stats['baseline']['exact_hits']:2d}/15 | "
          f"L4={stats['ablate_attn_L4']['exact_hits']:2d}/15 | L9={stats['ablate_attn_L9']['exact_hits']:2d}/15", flush=True)

print(f"\nDONE exp_cross_scale in {int(time.time()-t0)}s -> {OUT_JSON}", flush=True)
