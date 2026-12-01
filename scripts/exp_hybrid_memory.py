#!/usr/bin/env python3
"""Multi-trial robustness sweep & multi-passage GDN gate analysis for Olmicro-2.7B."""

import json
import math
import pathlib
import random
import statistics
import subprocess
import time
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = str(ROOT / "olmicro_vk")
MODEL = str(ROOT / "models" / "olmicro-2.7b-base")
SHADERS = str(ROOT / "shaders")
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
OUT_JSON = DATA_DIR / "results_hybrid.json"

tok = Tokenizer.from_file(str(ROOT / "models" / "olmicro-2.7b-base" / "tokenizer.json"))

CORPORA = [
    # 0. Facility Inspection Logs
    [
        "In coastal observatories, automated tide gauges record sea level fluctuations every six minutes across seasonal cycles.",
        "Civic water utilities inspect pressure valves and acoustic sensors each autumn to detect subsurface main leaks early.",
        "Alpine weather stations rely on heated anemometers to prevent rime ice buildup during winter windstorms.",
        "Structural engineers evaluate bridge expansion joints using strain gauges mounted beneath primary steel girders.",
        "Backup diesel generators undergo weekly load-bank cycling to verify voltage stability under sudden breaker transfer.",
        "Substation transformers log top-oil thermal gradients alongside ambient humidity readings every quarter hour.",
    ],
    # 1. Systems & Science Prose
    [
        "Modern compiler pipelines lower high-level tensor expressions into tiled loops tailored to shared-memory hierarchies.",
        "Astronomers calibrate infrared spectrographs against known atmospheric absorption lines before measuring distant galaxies.",
        "Distributed consensus protocols separate leader election from log replication to maintain availability under packet loss.",
        "Oceanographic buoys drift along subtropical gyres while transmitting salinity and upper-thermocline temperature profiles.",
        "Hardware verification teams combine randomized instruction streams with formal equivalence checks on arithmetic units.",
        "Botanical archives preserve dried herbarium specimens alongside handwritten field notes on elevation and soil moisture.",
    ],
    # 2. Software Engineering & Operations Reports
    [
        "Asynchronous message queues decouple bursty ingestion workers from downstream indexing jobs during traffic spikes.",
        "Canary deployment controllers monitor tail latency percentiles before promoting immutable container builds to production.",
        "Storage engine compaction merges sorted string tables in the background to keep point-lookup read amplification bounded.",
        "Library digitization projects photograph fragile bindings under diffuse lighting to avoid thermal stress on parchment.",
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

DECAY_PASSAGES = {
    "systems_prose": (
        "GPU kernel engineering balances memory bandwidth saturation against shared-memory reuse. When a single-token decode pass "
        "streams gigabytes of weights across DRAM, operational intensity remains low unless workgroups coalesce loads and accumulate "
        "inside fast subgroup registers. Speculative verification batches K plus 1 tokens so each weight matrix serves multiple steps "
        "in one sweep while local scratchpads buffer uncommitted recurrent state.\n\n"
    ) * 32,
    "python_code": (
        "def binary_search(nums, target):\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = lo + (hi - lo) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        if nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n\n"
        "def prefix_sums(values):\n"
        "    total = 0\n"
        "    out = []\n"
        "    for v in values:\n"
        "        total += v\n"
        "        out.append(total)\n"
        "    return out\n\n"
    ) * 20,
    "science_narrative": (
        "Deep ocean observatories anchor autonomous sensor strings four kilometers beneath the surface to chart abyssal mixing. "
        "Acoustic doppler profilers resolve subtle tidal currents across benthic ridges while dissolved oxygen optodes track cold "
        "bottom water spreading equatorward from polar margins. Every twelve months an acoustic release brings the instrument package "
        "back to the research vessel for radiometric calibration.\n\n"
    ) * 30,
    "facility_logs": "\n".join(
        f"Log {i:04d}: " + CORPORA[0][i % len(CORPORA[0])] for i in range(120)
    ),
    "math_optimization": (
        "Given a strictly convex twice-differentiable objective, projected gradient descent converges linearly at a rate determined "
        "by the condition number of the Hessian over the feasible polytope. Adding Nesterov momentum accelerates the worst-case "
        "bound from inverse step count to inverse square of step count while preserving per-iteration linear arithmetic complexity.\n\n"
    ) * 38,
    "technical_dialogue": (
        "Engineer: When the recurrent state decays exponentially at rate g per token, what happens if g sits near 0.999?\n"
        "Reviewer: Over one thousand tokens the surviving fraction is roughly 0.999 to the thousandth power, around 36.8 percent.\n"
        "Engineer: Whereas if g drops to 0.70, almost nothing survives past twenty tokens, so those heads only track local syntax.\n"
        "Reviewer: Measuring direct retention at 1,000 tokens avoids noisy log extrapolations from short probes.\n\n"
    ) * 30,
}


def build_haystack(target_tokens: int, pin: str, depth_frac: float, domain_idx: int):
    prefix, nee_tpl, suffix = NEEDLE_TEMPLATES[domain_idx % len(NEEDLE_TEMPLATES)]
    sentences = CORPORA[domain_idx % len(CORPORA)]
    needle = nee_tpl.format(pin=pin)

    pre_ids = tok.encode(prefix, add_special_tokens=False).ids
    nee_ids = tok.encode(needle, add_special_tokens=False).ids
    suf_ids = tok.encode(suffix, add_special_tokens=False).ids

    budget = target_tokens - len(pre_ids) - len(nee_ids) - len(suf_ids)
    before_budget = max(1, int(budget * depth_frac))

    def fill_to(n_toks, start_idx):
        chunks = []
        idx = start_idx
        while len(chunks) < n_toks:
            s = f"Entry {idx:04d} (Batch {domain_idx + 1}): " + sentences[idx % len(sentences)] + "\n"
            chunks.extend(tok.encode(s, add_special_tokens=False).ids)
            idx += 1
        return chunks[:n_toks], idx

    before_ids, idx = fill_to(before_budget, 1)
    after_ids, _ = fill_to(max(0, budget - len(before_ids)), idx)
    prompt_ids = pre_ids + before_ids + nee_ids + after_ids
    query_start = len(prompt_ids)
    return prompt_ids + suf_ids, query_start


def start_stdio(max_ctx: int):
    p = subprocess.Popen(
        [BIN, "--model-dir", MODEL, "--shader-dir", SHADERS, "--max-ctx", str(max_ctx), "--serve-stdio"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
    )
    ready = p.stdout.readline().strip()
    if ready != "READY":
        raise RuntimeError(f"olmicro_vk serve-stdio failed: {ready!r}")
    return p


def ask(proc, ids, extra_fields, max_new=10):
    req = {
        "tokens": ids,
        "max_new_tokens": max_new,
        "temperature": 0.0,
        "eos_token_id": 99999999,
        **extra_fields,
    }
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()
    res = json.loads(proc.stdout.readline())
    text = tok.decode(res["generated"])
    return res, text


def score_output(text: str, pin: str):
    exact = pin in text
    prefix3 = pin[:3] in text
    return exact, prefix3


def cond_spec(cond_name: str, q_start: int):
    if cond_name == "baseline":
        return {}
    if cond_name == "wipe_all_24_gdn":
        return {"wipe_gdn_at": q_start}
    if cond_name == "blind_attn_win64":
        return {"attn_window": 64, "attn_window_from": q_start}
    if cond_name.startswith("ablate_attn_L"):
        layer = int(cond_name.split("L")[1])
        return {"ablate_attn_layer": layer}
    raise ValueError(cond_name)


def save_progress(results):
    OUT_JSON.write_text(json.dumps(results, indent=2))


t_start = time.time()
rng = random.Random(42)
PINS_10 = [f"{rng.randint(100000, 999999)}" for _ in range(10)]
DEPTHS_3 = [0.10, 0.50, 0.85]

CONDITIONS_4K = [
    "baseline",
    "wipe_all_24_gdn",
    "blind_attn_win64",
    "ablate_attn_L4",
    "ablate_attn_L9",
    "ablate_attn_L14",
    "ablate_attn_L19",
    "ablate_attn_L24",
    "ablate_attn_L29",
]

CONDITIONS_16K = [
    "baseline",
    "wipe_all_24_gdn",
    "blind_attn_win64",
    "ablate_attn_L19",
    "ablate_attn_L24",
]

results = {
    "model": "olmicro-2.7b-base",
    "design": {
        "pins_4k": PINS_10,
        "depths_4k": DEPTHS_3,
        "n_4k_trials": 30,
        "n_16k_trials": 3,
        "decay_window_tokens": 2048,
        "decay_passages": list(DECAY_PASSAGES.keys()),
    },
    "ablations_4k": {
        "summary": {},
        "trials": [],
    },
    "ablations_16k": {
        "summary": {},
        "trials": [],
    },
    "context_sweep": [],
    "gdn_decay": None,
}

print("=== PART D: Multi-Passage GDN Gate Retention (6 x 2,048 tokens) ===", flush=True)
per_passage_decay = {}
for pname, ptxt in DECAY_PASSAGES.items():
    d_ids = tok.encode(ptxt, add_special_tokens=False).ids[:2048]
    tf = ROOT / "tmp_tokens.txt"
    tf.write_text(",".join(map(str, d_ids)))
    d_out = subprocess.check_output(
        [BIN, "--model-dir", MODEL, "--shader-dir", SHADERS, "--max-ctx", "4096",
         "--tokens-file", str(tf), "--dump-gdn-decay"],
        text=True, stderr=subprocess.DEVNULL,
    )
    dj = json.loads(d_out.strip().splitlines()[-1])
    per_passage_decay[pname] = dj
    hls = [h for L in dj["layers"] for h in L["halflife_tokens"]]
    ret1k = [100.0 * (min(0.9999999, max(1e-9, g)) ** 1000) for L in dj["layers"] for g in L["mean_decay"]]
    print(f"  {pname:18s}: n_tok={dj['n_tokens']} | med_hl={statistics.median(hls):5.1f} | max_ret1k={max(ret1k):5.1f}%", flush=True)

n_lin = len(per_passage_decay["systems_prose"]["layers"])
n_heads = len(per_passage_decay["systems_prose"]["layers"][0]["mean_decay"])
agg_layers = []
all_mean_g, all_ret1k, all_ret2k, all_hl = [], [], [], []
for li in range(n_lin):
    layer_id = per_passage_decay["systems_prose"]["layers"][li]["layer"]
    g_arr, g_min_arr, g_max_arr, r1k_arr, r2k_arr, hl_arr = [], [], [], [], [], []
    for h in range(n_heads):
        gs = [per_passage_decay[p]["layers"][li]["mean_decay"][h] for p in DECAY_PASSAGES]
        g_avg = statistics.mean(gs)
        g_c = min(0.9999999, max(1e-9, g_avg))
        r1k = 100.0 * (g_c ** 1000)
        r2k = 100.0 * (g_c ** 2000)
        hl = math.log(0.5) / math.log(g_c)
        g_arr.append(round(g_avg, 6))
        g_min_arr.append(round(min(gs), 6))
        g_max_arr.append(round(max(gs), 6))
        r1k_arr.append(round(r1k, 2))
        r2k_arr.append(round(r2k, 2))
        hl_arr.append(round(hl, 2))
        all_mean_g.append(g_avg)
        all_ret1k.append(r1k)
        all_ret2k.append(r2k)
        all_hl.append(hl)
    agg_layers.append({
        "layer": layer_id,
        "mean_decay": g_arr,
        "min_decay_across_passages": g_min_arr,
        "max_decay_across_passages": g_max_arr,
        "retention_1k_pct": r1k_arr,
        "retention_2k_pct": r2k_arr,
        "halflife_tokens_unbounded": hl_arr,
        "halflife_within_2k_capped": [round(min(x, 2048.0), 2) for x in hl_arr],
    })

results["gdn_decay"] = {
    "n_passages": len(DECAY_PASSAGES),
    "tokens_per_passage": 2048,
    "summary": {
        "total_heads": len(all_hl),
        "fast_lt10_tok": sum(1 for x in all_hl if x < 10.0),
        "short_lt100_tok": sum(1 for x in all_hl if x < 100.0),
        "median_halflife_tok": round(statistics.median(all_hl), 2),
        "heads_exceeding_2048_tok_hl": sum(1 for x in all_hl if x > 2048.0),
        "heads_ge50pct_at_1k": sum(1 for r in all_ret1k if r >= 50.0),
        "heads_ge80pct_at_1k": sum(1 for r in all_ret1k if r >= 80.0),
        "max_retention_1k_pct": round(max(all_ret1k), 2),
        "max_retention_2k_pct": round(max(all_ret2k), 2),
        "max_halflife_unbounded": round(max(all_hl), 1),
    },
    "layers": agg_layers,
    "per_passage_medians": {
        p: round(statistics.median(h for L in dj["layers"] for h in L["halflife_tokens"]), 2)
        for p, dj in per_passage_decay.items()
    },
}
save_progress(results)
print("  GDN 6x2K summary:", results["gdn_decay"]["summary"], flush=True)

# Start single persistent 20K server for 4K matrix, 16K confirmation, and 1K/8K sweep
proc = start_stdio(max_ctx=20000)

print("\n=== PART A: 4K Robustness Sweep (N=30: 10 PINs x 3 depths x 9 conditions = 270 runs) ===", flush=True)
trial_idx = 0
cond_stats_4k = {c: {"exact_hits": 0, "prefix3_hits": 0, "by_depth": {str(d): 0 for d in DEPTHS_3}} for c in CONDITIONS_4K}

for p_idx, pin in enumerate(PINS_10):
    for d_idx, depth in enumerate(DEPTHS_3):
        trial_idx += 1
        domain_idx = (p_idx + d_idx) % 3
        ids, q_start = build_haystack(4096, pin, depth, domain_idx)
        row = {
            "trial": trial_idx,
            "pin": pin,
            "depth": depth,
            "domain_idx": domain_idx,
            "context_tokens": len(ids),
            "query_start": q_start,
            "conditions": {},
        }
        for cname in CONDITIONS_4K:
            extra = cond_spec(cname, q_start)
            res, text = ask(proc, ids, extra, max_new=10)
            exact, pref3 = score_output(text, pin)
            row["conditions"][cname] = {
                "hit": exact,
                "prefix3_hit": pref3,
                "generated_text": text,
                "prefill_ms": round(res["prefill_ms"], 1),
            }
            cond_stats_4k[cname]["exact_hits"] += int(exact)
            cond_stats_4k[cname]["prefix3_hits"] += int(pref3)
            cond_stats_4k[cname]["by_depth"][str(depth)] += int(exact)
        results["ablations_4k"]["trials"].append(row)
        save_progress(results)
        l19_txt = row["conditions"]["ablate_attn_L19"]["generated_text"].strip().replace("\n", " ")[:24]
        print(
            f"  [4K {trial_idx:2d}/30 | pin={pin} d={int(depth*100):2d}% dom={domain_idx}] "
            f"base={row['conditions']['baseline']['hit']!s:5s} wipeGDN={row['conditions']['wipe_all_24_gdn']['hit']!s:5s} "
            f"blindA={row['conditions']['blind_attn_win64']['hit']!s:5s} L19={row['conditions']['ablate_attn_L19']['hit']!s:5s} ({l19_txt!r}) "
            f"elapsed={int(time.time()-t_start)}s",
            flush=True,
        )

for cname, st in cond_stats_4k.items():
    st["rate_pct"] = round(100.0 * st["exact_hits"] / 30.0, 1)
    st["total"] = 30
results["ablations_4k"]["summary"] = cond_stats_4k
save_progress(results)

print("\n=== PART B: 16K Confirmation Sweep (N=3 trials x 5 conditions = 15 runs) ===", flush=True)
PINS_16K = PINS_10[:3]
DEPTHS_16K = [0.15, 0.50, 0.85]
cond_stats_16k = {c: {"exact_hits": 0, "prefix3_hits": 0, "total": 3} for c in CONDITIONS_16K}

for idx, (pin, depth) in enumerate(zip(PINS_16K, DEPTHS_16K)):
    ids, q_start = build_haystack(16384, pin, depth, idx % 3)
    row = {"trial": idx + 1, "pin": pin, "depth": depth, "context_tokens": len(ids), "conditions": {}}
    for cname in CONDITIONS_16K:
        extra = cond_spec(cname, q_start)
        res, text = ask(proc, ids, extra, max_new=10)
        exact, pref3 = score_output(text, pin)
        row["conditions"][cname] = {
            "hit": exact,
            "prefix3_hit": pref3,
            "generated_text": text,
            "prefill_ms": round(res["prefill_ms"], 1),
        }
        cond_stats_16k[cname]["exact_hits"] += int(exact)
        cond_stats_16k[cname]["prefix3_hits"] += int(pref3)
    results["ablations_16k"]["trials"].append(row)
    save_progress(results)
    print(f"  [16K {idx+1}/3 | pin={pin} d={int(depth*100)}%] " +
          " ".join(f"{c}={row['conditions'][c]['hit']}" for c in CONDITIONS_16K), flush=True)

for cname, st in cond_stats_16k.items():
    st["rate_pct"] = round(100.0 * st["exact_hits"] / 3.0, 1)
results["ablations_16k"]["summary"] = cond_stats_16k

print("\n=== PART C: Context Length Sweep (1K, 4K, 8K, 16K x3; 32K x1) ===", flush=True)
sweep_entries = []
for ctx_len in [1024, 8192]:
    hits = 0
    prefills = []
    for idx, (pin, depth) in enumerate(zip(PINS_16K, DEPTHS_16K)):
        ids, _ = build_haystack(ctx_len, pin, depth, idx % 3)
        res, text = ask(proc, ids, {}, max_new=10)
        hits += int(pin in text)
        prefills.append(res["prefill_ms"])
    sweep_entries.append({
        "context_tokens": ctx_len,
        "hits": hits,
        "total": 3,
        "mean_prefill_ms": round(statistics.mean(prefills), 1),
    })
    print(f"  ctx={ctx_len:5d}: {hits}/3 | prefill={statistics.mean(prefills):.1f}ms", flush=True)

# Reuse already-measured 4K (30 trials) and 16K (3 trials) baseline entries
pref_4k = statistics.mean(t["conditions"]["baseline"]["prefill_ms"] for t in results["ablations_4k"]["trials"])
pref_16k = statistics.mean(t["conditions"]["baseline"]["prefill_ms"] for t in results["ablations_16k"]["trials"])
sweep_entries.append({
    "context_tokens": 4096,
    "hits": cond_stats_4k["baseline"]["exact_hits"],
    "total": 30,
    "mean_prefill_ms": round(pref_4k, 1),
})
sweep_entries.append({
    "context_tokens": 16384,
    "hits": cond_stats_16k["baseline"]["exact_hits"],
    "total": 3,
    "mean_prefill_ms": round(pref_16k, 1),
})

proc.stdin.close()
proc.wait()

# 32K check (n=1 to keep wall clock reasonable; explicitly labeled n=1)
proc32 = start_stdio(max_ctx=36000)
ids32, _ = build_haystack(32768, PINS_10[0], 0.25, 0)
res32, text32 = ask(proc32, ids32, {}, max_new=10)
sweep_entries.append({
    "context_tokens": 32768,
    "hits": int(PINS_10[0] in text32),
    "total": 1,
    "mean_prefill_ms": round(res32["prefill_ms"], 1),
    "sample_output": text32,
})
proc32.stdin.close()
proc32.wait()
print(f"  ctx=32768: {sweep_entries[-1]['hits']}/1 | prefill={res32['prefill_ms']:.1f}ms | {text32!r}", flush=True)

results["context_sweep"] = sorted(sweep_entries, key=lambda r: r["context_tokens"])
save_progress(results)
print(f"\nDONE all robustness sweeps in {int(time.time() - t_start)}s -> {OUT_JSON}", flush=True)
