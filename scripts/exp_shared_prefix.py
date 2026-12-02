#!/usr/bin/env python3
"""Test which record a shared PIN prefix retrieves at two distances."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess

from exp_phase_recall import BINARY, MODEL, SHADERS, encode, hash_ids, load_rows, score
from recall_prompts import NEEDLE_TEMPLATES, fill_to


SEED = 20191201
CONTEXT = 512
GENERATE = 3
LAYERS = {"baseline": None, "mute_L19": 19, "mute_L14": 14, "mute_L24": 24, "sham": -1}


def queries(tok, seed=SEED):
    rng = random.Random(seed)
    triples = [str(n) for n in range(100, 1000) if len(encode(tok, str(n))) == 1]
    draws = rng.sample(triples, 24)
    for pair in range(8):
        domain = pair % len(NEEDLE_TEMPLATES)
        header_text, record_template, question_template = NEEDLE_TEMPLATES[domain]
        entity = ("Vault-9", "Sector-4", "Terminal-7")[domain]
        labels = [entity[:-1] + n for n in ("3", "8")]
        prefix, *suffixes = draws[pair * 3:pair * 3 + 3]
        pins = [prefix + s for s in suffixes]
        prefix_ids = encode(tok, " " + prefix)
        suffix_ids = [encode(tok, s)[0] for s in suffixes]
        if tok.decode(prefix_ids) != " " + prefix or tok.decode(prefix_ids[-1:]).lstrip(" ") != prefix:
            raise ValueError(f"Prefix does not end in a single three-digit token: {prefix}")
        header = encode(tok, header_text)
        order = [0, 1] if pair % 2 == 0 else [1, 0]
        block, offsets = [], {}
        for i in order:
            pin_ids = prefix_ids + [suffix_ids[i]]
            if encode(tok, " " + pins[i]) != pin_ids or tok.decode(pin_ids) != " " + pins[i]:
                raise ValueError(f"PIN does not have the required prefix/suffix segmentation: {pins[i]}")
            record = encode(tok, record_template.replace(entity, labels[i]).format(pin=pins[i]))
            matches = [j for j in range(len(record)) if record[j:j+len(pin_ids)] == pin_ids]
            if len(matches) != 1:
                raise ValueError(f"Could not identify one PIN in record: {pins[i]}")
            offsets[i] = len(block) + matches[0] + len(pin_ids) - 1
            block.extend(record)
        questions = [encode(tok, question_template.replace(entity, label)) for label in labels]
        if len(questions[0]) != len(questions[1]):
            raise ValueError("The two label questions must have equal token budgets")
        budget = CONTEXT - len(header) - len(block) - len(questions[0]) - len(prefix_ids)
        if budget <= 0:
            raise ValueError("No room for filler")
        filler, _ = fill_to(tok, budget, 1 + pair * 31, domain)
        for place, placement in enumerate(("far", "near")):
            before, after = ([], filler) if placement == "far" else (filler, [])
            start = len(header) + len(before)
            passage = header + before + block + after
            for i in (0, 1):
                ids = passage + questions[i] + prefix_ids
                pos = len(ids) - 1
                suffix_pos = start + offsets[i]
                if len(ids) != CONTEXT or ids[suffix_pos] != suffix_ids[i]:
                    raise AssertionError("Mismatched target position or prompt length")
                before_gold = tok.decode(ids, skip_special_tokens=False)
                after_gold = tok.decode(ids + [suffix_ids[i]], skip_special_tokens=False)
                if not before_gold.endswith(" " + prefix) or after_gold != before_gold + suffixes[i]:
                    raise ValueError("Gold suffix is not a single-token continuation in context")
                yield dict(
                    trial=pair * 4 + place * 2 + i + 1, pair_id=pair + 1, placement=placement,
                    domain_idx=domain, target_label=labels[i], decoy_label=labels[1-i],
                    record_order=[labels[j] for j in order], target_record_position=order.index(i)+1,
                    pin=pins[i], decoy_pin=pins[1-i], supplied_prefix=prefix, supplied_ids=prefix_ids,
                    target_suffix_id=suffix_ids[i], decoy_suffix_id=suffix_ids[1-i],
                    record_block_start=start, record_block_tokens=len(block),
                    target_suffix_position=suffix_pos, decoy_suffix_position=start+offsets[1-i],
                    conditioning_position=pos, distance=pos-suffix_pos, query_start=len(passage),
                    filler_sha256=hash_ids(filler), block_sha256=hash_ids(block),
                    passage_sha256=hash_ids(passage), prompt_sha256=hash_ids(ids), input_ids=ids,
                )


def predict(proc, tok, row, fields):
    ids = row["input_ids"]
    req = dict(tokens=ids, max_new_tokens=GENERATE, temperature=0.0, eos_token_id=99999999, **fields)
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"Engine closed stdout (status {proc.poll()})")
    response = json.loads(line)
    generated = response.get("generated")
    if not isinstance(generated, list) or len(generated) != GENERATE:
        raise RuntimeError(f"Incomplete engine response: {response}")
    before = tok.decode(ids, skip_special_tokens=False)
    after = tok.decode(ids + generated, skip_special_tokens=False)
    if not after.startswith(before):
        raise ValueError("Cannot isolate decoded continuation")
    continuation = after[len(before):]
    return dict(generated_ids=generated, generated_text=tok.decode(generated, skip_special_tokens=False),
                continuation_text=continuation, raw_response=response, first_token_id=generated[0],
                first_token_hit=generated[0] == row["target_suffix_id"],
                first_token_decoy=generated[0] == row["decoy_suffix_id"],
                **score(continuation, True, row["pin"], row["decoy_pin"]))


def run(output):
    from tokenizers import Tokenizer
    tokenizer_path = MODEL / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer_path))
    common = dict(study="shared_prefix", schema_version=1, model=MODEL.name, seed=SEED,
                  binary_sha256=hashlib.sha256(BINARY.read_bytes()).hexdigest(),
                  tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                  context=CONTEXT, max_new_tokens=GENERATE)
    prompts = list(queries(tok))
    output.parent.mkdir(parents=True, exist_ok=True)
    proc = None
    with output.open("a+b") as out:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = load_rows(out)
        keys = {(p["trial"], condition) for p in prompts for condition in LAYERS}
        if done.keys() - keys:
            raise ValueError("Existing file contains unexpected trials or conditions")
        try:
            for prompt in prompts:
                pos = prompt["conditioning_position"]
                for condition, layer in LAYERS.items():
                    fields = {} if layer is None else dict(mute_attn_layer=layer, mute_attn_from=pos,
                                                            mute_attn_until=pos+1)
                    row = {**common, **prompt, "condition": condition, "intervention": fields}
                    key = (row["trial"], condition)
                    if key in done:
                        if any(done[key].get(k) != v for k, v in row.items()):
                            raise ValueError(f"Resume metadata mismatch at {key}")
                        continue
                    if proc is None:
                        proc = subprocess.Popen([str(BINARY), "--model-dir", str(MODEL),
                                                 "--shader-dir", str(SHADERS), "--max-ctx",
                                                 str(CONTEXT + GENERATE), "--serve-stdio"],
                                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
                        if proc.stdout.readline().strip() != "READY":
                            raise RuntimeError("Engine failed to issue READY")
                    row.update(predict(proc, tok, row, fields))
                    out.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
                    out.flush()
                    os.fsync(out.fileno())
                    print(f"{key} {row['placement']} {row['target_label']} {row['continuation_text']!r}", flush=True)
        finally:
            if proc is not None:
                proc.stdin.close()
                proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
