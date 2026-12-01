#!/usr/bin/env python3
"""Multi-prompt checkpoint evaluation for Olmicro-275M across Stage 1-3 snapshots."""

import json
import math
import pathlib
import random
import re
import statistics
import subprocess
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = str(ROOT / "olmicro_vk")
SHADERS = str(ROOT / "shaders")
tok = Tokenizer.from_file(str(ROOT / "models" / "olmicro-275m-base" / "tokenizer.json"))

CHECKPOINTS = [
    {"id": "stage1-step0000000", "label": "Step 0\n(Init)", "stage": "Stage 1: Pretrain", "tokens_b": 0.0,
     "dir": str(ROOT / "models/ckpts/stage1-step0000000")},
    {"id": "stage1-step0005000", "label": "5k\n(13B)", "stage": "Stage 1: Pretrain", "tokens_b": 13.1,
     "dir": str(ROOT / "models/ckpts/stage1-step0005000")},
    {"id": "stage1-step0020000", "label": "20k\n(52B)", "stage": "Stage 1: Pretrain", "tokens_b": 52.4,
     "dir": str(ROOT / "models/ckpts/stage1-step0020000")},
    {"id": "stage1-step0060000", "label": "60k\n(157B)", "stage": "Stage 1: Pretrain", "tokens_b": 157.3,
     "dir": str(ROOT / "models/ckpts/stage1-step0060000")},
    {"id": "stage1-step0161186", "label": "S1 Final\n(422B)", "stage": "Stage 1: Pretrain", "tokens_b": 422.5,
     "dir": str(ROOT / "models/ckpts/stage1-step0161186")},
    {"id": "stage2-step0038147", "label": "S2 Mid\n(522B)", "stage": "Stage 2: Mid-train", "tokens_b": 522.5,
     "dir": str(ROOT / "models/ckpts/stage2-step0038147")},
    {"id": "stage3-step0047684", "label": "S3 64K\n(622B)", "stage": "Stage 3: 64K Ext", "tokens_b": 622.5,
     "dir": str(ROOT / "models/olmicro-275m-base")},
]

FACT_SUITE = [
    ("The capital of France is", ["Paris"]),
    ("The capital of Japan is", ["Tokyo"]),
    ("The chemical symbol for gold on the periodic table is", ["Au"]),
    ("The planet closest to the Sun is", ["Mercury"]),
    ("The playwright who wrote Hamlet is William", ["Shakespeare"]),
    ("Water boils at standard atmospheric pressure at 100 degrees", ["Celsius"]),
]

MATH_SUITE = [
    ("Question: A train travels at 60 mph for 2.5 hours. How many miles does it travel?\nAnswer:", ["150"]),
    ("Question: What is 4 multiplied by 15?\nAnswer:", ["60"]),
    ("Question: If 120 apples are split equally into 4 boxes, how many apples are in each box?\nAnswer:", ["30"]),
    ("Question: What is 35 plus 47?\nAnswer:", ["82"]),
    ("Question: A car drives at 50 mph for 3 hours. How far does it travel?\nAnswer:", ["150"]),
    ("Question: A bookshelf has 8 shelves and each shelf holds 12 books. Total books:", ["96"]),
]

CODE_SUITE = [
    ("def fibonacci(n):\n    if n <= 1:\n        return", ["n"]),
    ("def factorial(n):\n    if n == 0:\n        return", ["1"]),
    ("def is_even(n):\n    return n % 2 ==", ["0"]),
    ("def square(x):\n    return x *", ["x"]),
    ("def max_of_two(a, b):\n    if a > b:\n        return a\n    return", ["b"]),
    ("def list_length(items):\n    return len(", ["items"]),
]

PPL_PASSAGES = [
    (
        "GPU kernel optimization relies on aligning memory access patterns with hardware cache lines and avoiding unnecessary "
        "CPU synchronization barriers. When a kernel streams large weight matrices from DRAM once per token, its arithmetic "
        "intensity is low and it sits squarely under the memory-bandwidth roof. Batching across multiple tokens raises "
        "operational intensity by reusing each weight load across the batch. Modern Vulkan compute shaders can achieve near-peak "
        "hardware memory bandwidth by packing bf16 weights, accumulating sums in fp32 subgroup registers, and eliminating host readbacks. "
        "In addition, keeping recurrent states in on-chip shared memory prevents speculative verification passes from mutating persistent "
        "buffers until accepted tokens are confirmed by target logits.\n"
    ) * 4,
    (
        "Astronomers study distant exoplanets by measuring tiny periodic dips in starlight as an orbiting planet passes in front "
        "of its host star. Combining transit photometry with radial velocity spectroscopy yields both planetary radius and mass, "
        "which directly constrains bulk density and separates rocky terrestrial worlds from hydrogen-rich gas giants. Space telescopes "
        "operating in the infrared can also detect water vapor, methane, and carbon dioxide signatures filtered through upper atmospheres.\n"
    ) * 5,
    (
        "Distributed storage systems achieve fault tolerance by replicating write-ahead logs across independent failure domains "
        "before acknowledging durability to clients. Leader election protocols prevent split-brain writes when network partitions divide "
        "clusters into majority and minority quorums. Background compaction merges immutable sorted tables, removes tombstones, and "
        "rebuilds bloom filters so point lookups avoid unnecessary disk seeks under heavy read concurrency.\n"
    ) * 5,
]

DECAY_PASSAGES = [
    # 1. Systems + engineering prose
    (
        "Modern Vulkan compute kernels execute across groups of thirty-two threads called subgroups or waves. "
        "Coalesced global memory loads read consecutive thirty-two-bit words across lanes so the memory controller services one wide transaction. "
        "Unaligned stride access forces serialized fetches and cuts effective bandwidth in half.\n\n"
    ) * 32,
    # 2. Python algorithms + tests
    (
        "def merge_sort(arr):\n"
        "    if len(arr) <= 1:\n"
        "        return arr\n"
        "    mid = len(arr) // 2\n"
        "    left = merge_sort(arr[:mid])\n"
        "    right = merge_sort(arr[mid:])\n"
        "    out = []\n"
        "    i = j = 0\n"
        "    while i < len(left) and j < len(right):\n"
        "        if left[i] <= right[j]:\n"
        "            out.append(left[i]); i += 1\n"
        "        else:\n"
        "            out.append(right[j]); j += 1\n"
        "    return out + left[i:] + right[j:]\n\n"
    ) * 14,
    # 3. Civic logs + narrative
    (
        "Station Inspectors recorded turbine pressure, coolant flow, valve seating, and bearing temperatures every fifteen minutes "
        "across twelve monitoring bays during the winter storm. Whenever grid frequency dipped below sixty hertz, backup flywheels "
        "engaged automatically while auxiliary relays logged voltage recovery within four hundred milliseconds.\n\n"
    ) * 28,
]

FILLER_SENTENCES = [
    "Automated tide gauges record coastal sea level fluctuations every six minutes across seasonal cycles.",
    "Compiler optimization passes transform high-level tensor graphs into fused hardware compute dispatches.",
    "Botanical collections catalogue pressed plant specimens with elevation coordinates and soil chemistry.",
    "Distributed message brokers buffer ingestion spikes so downstream storage nodes flush sequentially.",
    "Optical spectrographs calibrate wavelength scales against atomic emission lamps prior to observation.",
    "Structural engineers inspect suspension bridge cables using ultrasonic sensors mounted along anchor spans.",
]


def build_passkey(target_tokens: int, secret: str, depth_frac: float):
    pre = "Facility Inspection Archive.\n\n"
    nee = f"\nIMPORTANT RECORD: The secret launch code for Vault-9 is {secret}.\n\n"
    suf = "\nSummary Note: As recorded in the important record above, the secret launch code for Vault-9 is"
    pre_ids = tok.encode(pre, add_special_tokens=False).ids
    nee_ids = tok.encode(nee, add_special_tokens=False).ids
    suf_ids = tok.encode(suf, add_special_tokens=False).ids
    budget = target_tokens - len(pre_ids) - len(nee_ids) - len(suf_ids)
    before_n = max(1, int(budget * depth_frac))

    def fill(n, idx0):
        out = []
        idx = idx0
        while len(out) < n:
            s = f"Entry {idx:04d}: " + FILLER_SENTENCES[idx % len(FILLER_SENTENCES)] + "\n"
            out.extend(tok.encode(s, add_special_tokens=False).ids)
            idx += 1
        return out[:n], idx

    b_ids, idx = fill(before_n, 1)
    a_ids, _ = fill(max(0, budget - len(b_ids)), idx)
    return pre_ids + b_ids + nee_ids + a_ids + suf_ids


def start_stdio(mdir: str, max_ctx: int = 12288):
    p = subprocess.Popen(
        [BIN, "--model-dir", mdir, "--shader-dir", SHADERS, "--max-ctx", str(max_ctx), "--serve-stdio"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
    )
    ready = p.stdout.readline().strip()
    if ready != "READY":
        raise RuntimeError(f"serve-stdio failed for {mdir}: {ready!r}")
    return p


def ask_stdio(p, ids, max_new=24):
    req = {"tokens": ids, "max_new_tokens": max_new, "temperature": 0.0, "eos_token_id": 99999999}
    p.stdin.write(json.dumps(req) + "\n")
    p.stdin.flush()
    res = json.loads(p.stdout.readline())
    return tok.decode(res["generated"])


def run_cli_tokens_file(mdir: str, ids, extra):
    tf = ROOT / "tmp_tokens.txt"
    tf.write_text(",".join(map(str, ids)))
    out = subprocess.check_output(
        [BIN, "--model-dir", mdir, "--shader-dir", SHADERS, "--max-ctx", "4096",
         "--tokens-file", str(tf), *extra],
        text=True, stderr=subprocess.DEVNULL,
    )
    return json.loads(out.strip().splitlines()[-1])


rng = random.Random(2026)
PASSKEY_PINS = [f"{rng.randint(100000, 999999)}" for _ in range(3)]
PASSKEY_DEPTHS = [0.20, 0.50, 0.80]

rows = []
for ck in CHECKPOINTS:
    print(f"\n=== {ck['id']} ({ck['tokens_b']}B tokens) ===", flush=True)
    mdir = ck["dir"]
    proc = start_stdio(mdir, max_ctx=12288)

    def eval_suite(suite, max_new=24):
        hits = 0
        items = []
        for prompt, targets in suite:
            ids = tok.encode(prompt, add_special_tokens=False).ids
            text = ask_stdio(proc, ids, max_new=max_new)
            scored_span = text.split("\n")[0] if prompt.lstrip().startswith("def ") else text
            ok = any(
                re.search(r"(?<![A-Za-z0-9_])" + re.escape(t) + r"(?![A-Za-z0-9_])", scored_span)
                for t in targets
            )
            hits += int(ok)
            items.append({"prompt": prompt, "targets": targets, "hit": ok, "output": text})
        return {"hits": hits, "total": len(suite), "items": items}

    fact_res = eval_suite(FACT_SUITE, max_new=24)
    math_res = eval_suite(MATH_SUITE, max_new=32)
    code_res = eval_suite(CODE_SUITE, max_new=24)

    pk_trials = []
    pk_2k_hits = 0
    pk_10k_hits = 0
    for ctx_len in [2048, 10240]:
        for pin, depth in zip(PASSKEY_PINS, PASSKEY_DEPTHS):
            ids = build_passkey(ctx_len, pin, depth)
            text = ask_stdio(proc, ids, max_new=12)
            hit = pin in text
            if ctx_len == 2048:
                pk_2k_hits += int(hit)
            else:
                pk_10k_hits += int(hit)
            pk_trials.append({
                "context_tokens": len(ids), "depth": depth, "pin": pin,
                "hit": hit, "output": text,
            })

    proc.stdin.close()
    proc.wait()

    # PPL across 3 passages (256 tokens each)
    ppls = []
    losses = []
    for ptxt in PPL_PASSAGES:
        pids = tok.encode(ptxt, add_special_tokens=False).ids[:256]
        p_res = run_cli_tokens_file(mdir, pids, ["--eval-ppl"])
        ppls.append(p_res["ppl"])
        losses.append(p_res["loss"])
    mean_loss = statistics.mean(losses)
    mean_ppl = math.exp(mean_loss)

    # GDN decay across 3 diverse 1,024-token passages
    decay_runs = []
    for dtxt in DECAY_PASSAGES:
        dids = tok.encode(dtxt, add_special_tokens=False).ids[:1024]
        decay_runs.append(run_cli_tokens_file(mdir, dids, ["--dump-gdn-decay"]))

    n_lin = len(decay_runs[0]["layers"])
    n_heads = len(decay_runs[0]["layers"][0]["mean_decay"])
    head_mean_g = []
    head_ret_1k = []
    head_hl = []
    layers_summary = []
    for li in range(n_lin):
        layer_id = decay_runs[0]["layers"][li]["layer"]
        g_list, r_list, hl_list = [], [], []
        for h in range(n_heads):
            g_avg = statistics.mean(r["layers"][li]["mean_decay"][h] for r in decay_runs)
            g_c = min(0.9999999, max(1e-9, g_avg))
            ret_1k_pct = 100.0 * (g_c ** 1000)
            hl = math.log(0.5) / math.log(g_c)
            g_list.append(g_avg)
            r_list.append(ret_1k_pct)
            hl_list.append(hl)
            head_mean_g.append(g_avg)
            head_ret_1k.append(ret_1k_pct)
            head_hl.append(hl)
        layers_summary.append({
            "layer": layer_id,
            "mean_decay": [round(x, 6) for x in g_list],
            "retention_1k_pct": [round(x, 3) for x in r_list],
            "halflife_tokens": [round(x, 2) for x in hl_list],
        })

    hls_sorted = sorted(head_hl)
    ret_sorted = sorted(head_ret_1k)
    heads_ge50_at_1k = sum(1 for r in head_ret_1k if r >= 50.0)
    heads_ge10_at_1k = sum(1 for r in head_ret_1k if r >= 10.0)

    row = {
        "id": ck["id"],
        "label": ck["label"],
        "stage": ck["stage"],
        "tokens_b": ck["tokens_b"],
        "mean_loss": round(mean_loss, 4),
        "mean_ppl": round(mean_ppl, 2),
        "passage_ppls": [round(x, 2) for x in ppls],
        "facts": fact_res,
        "math": math_res,
        "code": code_res,
        "passkey_2k_hits": pk_2k_hits,
        "passkey_10k_hits": pk_10k_hits,
        "passkey_trials": pk_trials,
        "gdn_halflife_min": round(hls_sorted[0], 2),
        "gdn_halflife_median": round(statistics.median(hls_sorted), 2),
        "gdn_halflife_p90": round(hls_sorted[int(0.9 * len(hls_sorted))], 2),
        "gdn_halflife_max": round(hls_sorted[-1], 1),
        "gdn_ret1k_max_pct": round(ret_sorted[-1], 2),
        "gdn_ret1k_p95_pct": round(ret_sorted[int(0.95 * len(ret_sorted))], 2),
        "gdn_heads_ge50_at_1k": heads_ge50_at_1k,
        "gdn_heads_ge10_at_1k": heads_ge10_at_1k,
        "gdn_total_heads": len(head_hl),
        "gdn_layers": layers_summary,
    }
    rows.append(row)
    print(
        f"  PPL={row['mean_ppl']:.2f} | facts={fact_res['hits']}/6 math={math_res['hits']}/6 code={code_res['hits']}/6 | "
        f"PK(2k={pk_2k_hits}/3, 10k={pk_10k_hits}/3) | med_hl={row['gdn_halflife_median']:.1f} "
        f"ret1k_max={row['gdn_ret1k_max_pct']:.1f}% (>=50%@1k: {heads_ge50_at_1k}/{len(head_hl)})",
        flush=True,
    )

(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "data" / "results_checkpoints.json").write_text(json.dumps({
    "eval_design": {
        "fact_prompts": len(FACT_SUITE),
        "math_prompts": len(MATH_SUITE),
        "code_prompts": len(CODE_SUITE),
        "passkey_pins": PASSKEY_PINS,
        "passkey_depths": PASSKEY_DEPTHS,
        "ppl_passages": len(PPL_PASSAGES),
        "decay_passages": len(DECAY_PASSAGES),
        "decay_tokens_per_passage": 1024,
    },
    "checkpoints": rows,
}, indent=2))
print("\nSaved data/results_checkpoints.json")
