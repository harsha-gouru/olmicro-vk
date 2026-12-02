#!/usr/bin/env python3
"""Independently repeat the completed CPU held-out PIN group tests in Vulkan."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from exp_phase_recall import MODEL, ROOT, SHADERS, load_rows
from exp_pin_groups import conditions
from exp_shared_prefix import CONTEXT, queries

PROBE = ROOT / "probe_pin_group_vk"
LOGITS = ("top_logit", "target_logit", "foil_logit", "target_minus_decoy")


def read_reference(path, tok, tokenizer_hash):
    source = path.read_bytes()
    if not source.endswith(b"\n"):
        raise ValueError("Confirmation file must contain completed JSONL records")
    rows = [json.loads(line) for line in source.splitlines()]
    ref = {(r["trial"], r["condition"]): r for r in rows}
    if len(rows) != 160 or len(ref) != len(rows):
        raise ValueError("Expected 160 unique held-out confirmation rows")
    seed, group = rows[0]["seed"], rows[0]["selected_group"]
    if type(group) is not int or not 0 <= group < 8:
        raise ValueError("Invalid frozen group")
    ops = conditions(group)
    prompts = list(queries(tok, seed))
    if set(ref) != {(p["trial"], name) for p in prompts for name in ops}:
        raise ValueError("Confirmation trials/conditions do not match the held-out design")
    protocol = dict(study="pin_groups", phase="confirmation", selected_group=group, seed=seed,
                    model=MODEL.name, layer=19, dtype="float32", tokenizer_sha256=tokenizer_hash,
                    discovery_sha256=rows[0]["discovery_sha256"])
    for p in prompts:
        identity = {k:v for k,v in p.items() if k != "input_ids"}
        for name, (groups, keys) in ops.items():
            r = ref[p["trial"], name]
            expected = dict(**identity, **protocol, groups=list(groups), swap_keys=keys, swap_values=bool(groups))
            if any(r.get(k) != v for k,v in expected.items()):
                raise ValueError(f"Held-out prompt or intervention mismatch at {(p['trial'], name)}")
            if not all(math.isfinite(r[k]) for k in LOGITS):
                raise ValueError("Invalid CPU logit reference")
    return ref, prompts, ops, group, seed, hashlib.sha256(source).hexdigest()


def run(args):
    from tokenizers import Tokenizer
    if args.output.resolve() == args.confirmation.resolve():
        raise ValueError("Use separate confirmation source and repeat output")
    tokenizer = MODEL / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer))
    tok_hash = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    ref, prompts, ops, group, seed, source_hash = read_reference(args.confirmation, tok, tok_hash)
    common = dict(study="pin_groups_vulkan", schema_version=1, phase="confirmation", model=MODEL.name,
                  seed=seed, layer=19, selected_group=group, confirmation_sha256=source_hash,
                  tokenizer_sha256=tok_hash, binary_sha256=hashlib.sha256(PROBE.read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    proc = None
    with args.output.open("a+b") as out:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = load_rows(out)
        if done.keys() - ref.keys() or any(any(r.get(k) != v for k,v in common.items()) for r in done.values()):
            raise ValueError("Existing output has an incompatible binary, confirmation source or trial key")
        try:
            for p in prompts:
                trial = p["trial"]
                if all((trial,name) in done for name in ops):
                    continue
                if proc is None:
                    proc = subprocess.Popen([str(PROBE), str(MODEL), str(SHADERS), str(CONTEXT+3)],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
                    if proc.stdout.readline().strip() != "READY":
                        raise RuntimeError("Vulkan probe failed to issue READY")
                req = {k:p[k] for k in ("target_suffix_position", "decoy_suffix_position",
                                       "target_suffix_id", "decoy_suffix_id")}
                proc.stdin.write(json.dumps(dict(**req, tokens=p["input_ids"], selected_group=group))+"\n")
                proc.stdin.flush()
                reply = json.loads(proc.stdout.readline())
                results = reply.get("results", [])
                if [r["condition"] for r in results] != list(ops):
                    raise RuntimeError(f"Unexpected Vulkan conditions: {reply}")
                for r in results:
                    name = r["condition"]
                    key = trial, name
                    groups, keys = ops[name]
                    if r["group_mask"] != sum(1 << g for g in groups) or r["swap_keys"] != keys:
                        raise ValueError(f"Vulkan group mask mismatch at {key}")
                    cpu = ref[key]
                    top = r["first_token_id"]
                    r["target_minus_decoy"] = r["target_logit"] - r["foil_logit"]
                    row = dict(**common, **p, **r, groups=list(groups), swap_values=bool(groups),
                               first_token_text=tok.decode([top], skip_special_tokens=False),
                               cpu_first_token_id=cpu["first_token_id"], first_token_match=top == cpu["first_token_id"])
                    for k in LOGITS:
                        row["cpu_" + k] = cpu[k]
                        row[k + "_vk_minus_cpu"] = r[k] - cpu[k]
                    if key in done:
                        if done[key] != row:
                            raise ValueError(f"Partial Vulkan trial changed on resume: {key}")
                        continue
                    out.write((json.dumps(row, separators=(",", ":"))+"\n").encode())
                    out.flush()
                    os.fsync(out.fileno())
                print(f"Held-out Vulkan repeat {trial:02}/{len(prompts)}", flush=True)
        finally:
            if proc:
                proc.stdin.close()
                proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--confirmation", type=Path, required=True, help="Completed 160-row PyTorch held-out output")
    p.add_argument("--output", type=Path, required=True, help="Resumable Vulkan repeat JSONL")
    run(p.parse_args())
