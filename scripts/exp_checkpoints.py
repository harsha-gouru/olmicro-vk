#!/usr/bin/env python3
import json
import pathlib
import subprocess
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = str(ROOT / "olmicro_vk")
SHADERS = str(ROOT / "shaders")
tok = Tokenizer.from_file(str(ROOT / "models" / "olmicro-275m-base" / "tokenizer.json"))

CKPTS = [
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

PROMPTS = {
    "fact": "The capital of France is",
    "code": "def fibonacci(n):\n",
    "math": "Question: If a train travels at 60 mph for 2.5 hours, how many miles does it travel?\nAnswer:",
}

PPL_PASSAGE = (
    "In computer systems, performance is often bounded either by arithmetic throughput or by memory bandwidth. "
    "The roofline model captures this tradeoff on a two-dimensional plot of attainable FLOP/s against operational intensity. "
    "When a kernel streams large weight matrices from DRAM once per token, its arithmetic intensity is low and it sits squarely "
    "under the memory-bandwidth roof. Batching across multiple tokens raises operational intensity by reusing each weight load.\n\n"
    "def merge_sorted(a, b):\n"
    "    out = []\n"
    "    i = j = 0\n"
    "    while i < len(a) and j < len(b):\n"
    "        if a[i] <= b[j]:\n"
    "            out.append(a[i])\n"
    "            i += 1\n"
    "        else:\n"
    "            out.append(b[j])\n"
    "            j += 1\n"
    "    out.extend(a[i:])\n"
    "    out.extend(b[j:])\n"
    "    return out\n"
)

FILLER = [
    "Automated tide gauges record sea level fluctuations every six minutes across coastal stations.",
    "Compiler pipelines lower high-level tensor expressions into tiled loops for shared-memory hierarchies.",
    "Botanical archives preserve dried herbarium specimens alongside handwritten field notes on elevation.",
    "Astronomers calibrate infrared spectrographs against atmospheric absorption lines before measuring galaxies.",
    "Hardware verification teams combine randomized instruction streams with formal equivalence checks.",
    "Distributed consensus protocols separate leader election from log replication under packet loss.",
]

def build_passkey(target_tokens: int, secret: str = "482915"):
    pre = "Archive Log — Facility Inspection Records.\n\n"
    nee = f"\nIMPORTANT RECORD: The secret launch code for Vault-9 is {secret}.\n\n"
    suf = "\nSummary Note: As recorded in the important record above, the secret launch code for Vault-9 is"
    pre_ids = tok.encode(pre, add_special_tokens=False).ids
    nee_ids = tok.encode(nee, add_special_tokens=False).ids
    suf_ids = tok.encode(suf, add_special_tokens=False).ids
    budget = target_tokens - len(pre_ids) - len(nee_ids) - len(suf_ids)
    q = max(1, int(budget * 0.25))
    chunks, cur, idx = [], 0, 1
    while cur < budget:
        s = f"Entry {idx:04d}: " + FILLER[idx % len(FILLER)] + "\n"
        ids = tok.encode(s, add_special_tokens=False).ids
        chunks.extend(ids)
        cur += len(ids)
        idx += 1
    return pre_ids + chunks[:q] + nee_ids + chunks[q:budget] + suf_ids

ppl_ids = tok.encode(PPL_PASSAGE, add_special_tokens=False).ids[:256]
pk_2k = build_passkey(2048)
pk_10k = build_passkey(10240)

rows = []
for ck in CKPTS:
    print(f"=== Evaluating {ck['id']} ===", flush=True)
    mdir = ck["dir"]
    # 1. Completions
    comps = {}
    for k, p in PROMPTS.items():
        ids = tok.encode(p, add_special_tokens=False).ids
        out = subprocess.check_output(
            [BIN, "--model-dir", mdir, "--shader-dir", SHADERS, "--max-ctx", "4096",
             "--tokens", ",".join(map(str, ids)), "--max-new", "32", "--temp", "0.0"],
            text=True, stderr=subprocess.PIPE,
        )
        res = json.loads(out.strip().splitlines()[-1])
        comps[k] = tok.decode(res["generated"])
        print(f"  {k}: {comps[k]!r}")

    # 2. Perplexity
    ppl_out = subprocess.check_output(
        [BIN, "--model-dir", mdir, "--shader-dir", SHADERS, "--max-ctx", "4096",
         "--tokens", ",".join(map(str, ppl_ids)), "--eval-ppl"],
        text=True, stderr=subprocess.PIPE,
    )
    ppl_res = json.loads(ppl_out.strip().splitlines()[-1])
    print(f"  ppl={ppl_res['ppl']:.2f} (loss={ppl_res['loss']:.4f})")

    # 3. Passkey 2K and 10K
    pk_res = {}
    for label, p_ids in [("2k", pk_2k), ("10k", pk_10k)]:
        tf = ROOT / "tmp_tokens.txt"
        tf.write_text(",".join(map(str, p_ids)))
        p_out = subprocess.check_output(
            [BIN, "--model-dir", mdir, "--shader-dir", SHADERS, "--max-ctx", "12288",
             "--tokens-file", str(tf), "--max-new", "12", "--temp", "0.0"],
            text=True, stderr=subprocess.PIPE,
        )
        r = json.loads(p_out.strip().splitlines()[-1])
        txt = tok.decode(r["generated"])
        pk_res[label] = {"hit": "482915" in txt, "text": txt}
        print(f"  passkey_{label}: hit={pk_res[label]['hit']} | {txt!r}")

    # 4. GDN decay distribution
    d_out = subprocess.check_output(
        [BIN, "--model-dir", mdir, "--shader-dir", SHADERS, "--max-ctx", "4096",
         "--tokens", ",".join(map(str, ppl_ids)), "--dump-gdn-decay"],
        text=True, stderr=subprocess.PIPE,
    )
    d_res = json.loads(d_out.strip().splitlines()[-1])
    hls = sorted(h for L in d_res["layers"] for h in L["halflife_tokens"])
    print(f"  gdn halflife min={hls[0]:.2f} med={hls[len(hls)//2]:.2f} max={hls[-1]:.1f}")

    rows.append({
        "id": ck["id"],
        "label": ck["label"],
        "stage": ck["stage"],
        "tokens_b": ck["tokens_b"],
        "completions": comps,
        "loss": ppl_res["loss"],
        "ppl": ppl_res["ppl"],
        "passkey": pk_res,
        "gdn_halflife_min": hls[0],
        "gdn_halflife_median": hls[len(hls)//2],
        "gdn_halflife_p90": hls[int(len(hls)*0.9)],
        "gdn_halflife_max": hls[-1],
        "gdn_layers": d_res["layers"],
    })

(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "data" / "results_checkpoints.json").write_text(json.dumps({"checkpoints": rows}, indent=2))
print("Saved data/results_checkpoints.json")
