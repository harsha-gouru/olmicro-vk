#!/usr/bin/env python3
"""Measure counterfactual first-token logits by exchanging two source cache vectors."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

from exp_phase_recall import MODEL, ROOT, SHADERS, encode, load_rows
from exp_shared_prefix import CONTEXT, SEED, queries


PROBE = ROOT / "probe_pin_cache"
OPS = {
    "baseline": (None, None, None),
    "L19_suffix_keys": (19, "suffix", "keys"),
    "L19_suffix_values": (19, "suffix", "values"),
    "L19_suffix_both": (19, "suffix", "keys_and_values"),
    "L19_prefix_values": (19, "prefix", "values"),
    "L14_suffix_values": (14, "suffix", "values"),
    "L24_suffix_values": (24, "suffix", "values"),
    "L19_mute_output": (19, "final_prefix", "residual"),
    "L14_mute_output": (14, "final_prefix", "residual"),
    "L24_mute_output": (24, "final_prefix", "residual"),
}
REFERENCE_CONDITIONS = {"baseline": "baseline", "L19_mute_output": "mute_L19",
                        "L14_mute_output": "mute_L14", "L24_mute_output": "mute_L24"}


def run(args):
    from tokenizers import Tokenizer
    tokenizer_path = MODEL / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer_path))
    prompts = list(queries(tok))
    periods = encode(tok, ".")
    if len(periods) != 1 or tok.decode(periods) != ".":
        raise ValueError("Period must have exactly one token")
    references = {}
    if args.shared_results:
        with args.shared_results.open() as src:
            for line in src:
                row = json.loads(line)
                if row["condition"] in REFERENCE_CONDITIONS.values():
                    key = row["trial"], row["condition"]
                    if key in references:
                        raise ValueError(f"Duplicate shared-prefix reference {key}")
                    references[key] = row
    common = dict(study="pin_cache", schema_version=2, model=MODEL.name, seed=SEED,
                  binary_sha256=hashlib.sha256(PROBE.read_bytes()).hexdigest(), context=CONTEXT,
                  tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest())
    proc = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a+b") as out:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = load_rows(out)
        keys = {(p["trial"], op) for p in prompts for op in OPS}
        if done.keys() - keys:
            raise ValueError("Existing file contains unexpected trials or conditions")
        try:
            for p in prompts:
                trial, ids = p["trial"], p["input_ids"]
                a, b = p["target_suffix_position"], p["decoy_suffix_position"]
                if not 0 < min(a,b) <= max(a,b) < p["conditioning_position"] or a == b:
                    raise ValueError("Source slots must be distinct and precede the query readout")
                if ids[a-1] != ids[-1] or ids[b-1] != ids[-1]:
                    raise ValueError("Source slots must immediately follow their shared prefix token")
                if tok.decode(ids+periods, skip_special_tokens=False) != tok.decode(ids, skip_special_tokens=False)+".":
                    raise ValueError("Period token must append directly to prefix")
                metadata = {}
                for name, (layer, source, component) in OPS.items():
                    slots = [a - int(source == "prefix"), b - int(source == "prefix")] if source in ("prefix", "suffix") else None
                    row = {**common, **p, "condition": name, "layer": layer, "source": source,
                           "component": component, "swapped_positions": slots, "period_id": periods[0]}
                    if args.shared_results and name in REFERENCE_CONDITIONS:
                        ref = references.get((trial, REFERENCE_CONDITIONS[name]))
                        if ref is None or ref["input_ids"] != ids:
                            raise ValueError(f"Missing or inconsistent shared-prefix reference for {(trial, name)}")
                        row["reference_first_token_id"] = ref["first_token_id"]
                        row["reference_binary_sha256"] = ref["binary_sha256"]
                    key = trial, name
                    if key in done and any(done[key].get(k) != v for k,v in row.items()):
                        raise ValueError(f"Resume metadata mismatch at {key}")
                    metadata[name] = row
                if all((trial, op) in done for op in OPS):
                    continue
                if proc is None:
                    proc = subprocess.Popen([str(PROBE), str(MODEL), str(SHADERS), str(CONTEXT+3)],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
                    if proc.stdout.readline().strip() != "READY":
                        raise RuntimeError("Probe failed to issue READY")
                req = {k:p[k] for k in ("target_suffix_position", "decoy_suffix_position",
                                        "target_suffix_id", "decoy_suffix_id")}
                proc.stdin.write(json.dumps(dict(**req, tokens=ids, period_id=periods[0]))+"\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"Probe closed stdout (status {proc.poll()})")
                response = json.loads(line)
                results = response.get("results", [])
                if [x["condition"] for x in results] != list(OPS):
                    raise RuntimeError(f"Incomplete or unexpected probe conditions: {response}")
                gpu_id = response["gpu_baseline_id"]
                if results[0]["top"]["id"] != gpu_id:
                    raise ValueError(f"Intact argmax parity failed on trial {trial}")
                for res in results:
                    name = res["condition"]
                    if ("reference_first_token_id" in metadata[name] and
                            res["top"]["id"] != metadata[name]["reference_first_token_id"]):
                        raise ValueError(f"Shared-prefix argmax parity failed on {(trial, name)}")
                    row = dict(metadata[name], **res, gpu_baseline_id=gpu_id,
                               first_token_id=res["top"]["id"],
                               first_token_text=tok.decode([res["top"]["id"]], skip_special_tokens=False),
                               target_minus_decoy=res["target"]["logit"] - res["decoy"]["logit"])
                    if (trial, name) in done:
                        if row != done[trial, name]:
                            raise ValueError(f"Partial trial was not reproduced: {(trial, name)}")
                        continue
                    out.write((json.dumps(row, separators=(",", ":"))+"\n").encode())
                    out.flush()
                    os.fsync(out.fileno())
                print(f"trial {trial:02} {p['placement']} {p['target_label']}: {len(OPS)} conditions", flush=True)
        finally:
            if proc:
                proc.stdin.close()
                proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shared-results", type=Path, help="Check baseline and three mute first token IDs from the shared-prefix run")
    run(parser.parse_args())
