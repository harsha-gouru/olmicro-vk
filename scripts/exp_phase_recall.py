#!/usr/bin/env python3
"""Reproduce the original PINs and test passage/query/answer attention timing."""

import argparse
import fcntl
import hashlib
import json
import os
import pathlib
import random
import re
import subprocess

from recall_prompts import NEEDLE_TEMPLATES, build_haystack, fill_to

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "olmicro-2.7b-base"
ARCHIVE = ROOT / "data" / "results_hybrid.json"
BINARY = ROOT / "olmicro_vk"
SHADERS = ROOT / "shaders"
ARCHIVED_CONDITIONS = {"baseline": "baseline", "legacy_full": "ablate_attn_L19"}
ORIGINAL = ("baseline", "legacy_full", "sham_query", "passage_only", "query_answer", "answer_only",
            "supplied_baseline", "supplied_query_answer", "supplied_answer_only", "supplied_suffix_step", "supplied_full")
PAIRED = tuple(c for c in ORIGINAL if c not in ("legacy_full", "supplied_full"))
GENERATE = 10


def encode(tok, s):
    return tok.encode(s, add_special_tokens=False).ids


def hash_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def original_queries(tok, archive, limit):
    for row in archive["ablations_4k"]["trials"][:limit]:
        domain, depth, pin = row["domain_idx"], row["depth"], row["pin"]
        ids, q = build_haystack(tok, 4096, pin, depth, domain)
        if (len(ids), q) != (row["context_tokens"], row["query_start"]):
            raise ValueError(f"Archived prompt boundaries differ on trial {row['trial']}")
        metadata = dict(trial=row["trial"], pin=pin, depth=depth, domain_idx=domain,
                        pair_id=None, target_label=None, decoy_pin=None)
        yield ids, q, metadata, row["conditions"]


def paired_queries(tok, archive, limit, context):
    rng = random.Random(20261201)
    old = archive["design"]["pins_4k"]
    prefixes = {pin[:3] for pin in old}
    suffixes = {pin[3:] for pin in old}
    entities = ("Vault-9", "Sector-4", "Terminal-7")
    for pair in range(limit):
        domain = pair % 3
        header, record, query = NEEDLE_TEMPLATES[domain]
        entity = entities[domain]
        labels = [entity[:-1] + n for n in ("3", "8")]
        pins = []
        while len(pins) < 2:
            pin = str(rng.randint(100000, 999999))
            if pin[:3] not in prefixes and pin[3:] not in suffixes:
                pins.append(pin)
                prefixes.add(pin[:3])
                suffixes.add(pin[3:])
        # Each domain has both record orders across its two passages.
        order = (0, 1) if pair % 2 == 0 else (1, 0)
        questions = [encode(tok, query.replace(entity, label)) for label in labels]
        if len(questions[0]) != len(questions[1]):
            raise ValueError("Both entity questions must use the same token budget")
        passage = encode(tok, header)
        records = [encode(tok, record.replace(entity, labels[i]).format(pin=pins[i])) for i in order]
        budget = context - len(passage) - sum(map(len, records)) - len(questions[0])
        if budget < 64:
            raise ValueError("Insufficient filler space for two distinct record depths")
        idx = 1
        record_starts = []
        gaps = (budget // 4, budget // 2, budget - budget // 4 - budget // 2)
        for position, gap in enumerate(gaps):
            filler, idx = fill_to(tok, gap, idx, domain)
            passage.extend(filler)
            if position < 2:
                record_starts.append(len(passage))
                passage.extend(records[position])
        q = len(passage)
        for i in (0, 1):
            metadata = dict(trial=2*pair+i+1, pair_id=pair+1, domain_idx=domain,
                            pin=pins[i], decoy_pin=pins[1-i], target_label=labels[i],
                            decoy_label=labels[1-i], target_record_position=order.index(i)+1,
                            record_order=[labels[j] for j in order], record_starts=record_starts)
            yield passage + questions[i], q, metadata, {}


def intervention(condition, q, n, supplied_length):
    if condition == "sham_query":
        return {"mute_attn_layer": -1, "mute_attn_from": q}
    if condition == "legacy_full":
        return {"ablate_attn_layer": 19}
    window = condition.replace("supplied_", "")
    if window == "baseline":
        return {}
    fields = {"mute_attn_layer": 19}
    if window == "passage_only":
        return {**fields, "mute_attn_from": 0, "mute_attn_until": q}
    # Position n-1 processes the last unforced question token and predicts
    # the first answer token, including when correct answer tokens are supplied.
    start = {"query_answer": q, "answer_only": n-1, "suffix_step": n+supplied_length-1, "full": 0}
    return {**fields, "mute_attn_from": start[window]}


def score(raw, supplied, pin, decoy):
    # Leading whitespace is allowed only before the first digit of an answer.
    # A fourth generated digit after a supplied three makes a seven-digit answer.
    m = re.match(r"[0-9]+" if supplied else r"\s*([0-9]+)", raw)
    digits = (m.group(0) if supplied else m.group(1)) if m else ""
    target = pin[3:] if supplied else pin
    decoy_target = decoy[3:] if supplied and decoy else decoy
    return dict(leading_digits=digits, hit=digits == target,
                target_with_extra_digits=(digits.startswith(target) and len(digits) > len(target)),
                prefix3_hit=None if supplied else digits.startswith(pin[:3]),
                decoy_hit=None if decoy is None else digits == decoy_target)


def ask(proc, tok, ids, fields):
    request = dict(tokens=ids, max_new_tokens=GENERATE, temperature=0.0, eos_token_id=99999999, **fields)
    proc.stdin.write(json.dumps(request) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"Engine closed stdout (status {proc.poll()})")
    res = json.loads(line)
    generated = res.get("generated")
    if not isinstance(generated, list) or len(generated) != GENERATE:
        raise RuntimeError(f"Incomplete engine answer: {res}")
    return generated, tok.decode(generated), res.get("prefill_ms"), res.get("restored_prefix_tokens", 0)


def load_rows(f):
    """An interrupted final write can be discarded; all preceding lines must parse."""
    done = {}
    f.seek(0)
    while True:
        pos = f.tell()
        raw = f.readline()
        if not raw:
            return done
        if not raw.endswith(b"\n"):
            f.truncate(pos)
            f.seek(pos)
            return done
        row = json.loads(raw)
        key = row["trial"], row["condition"]
        if key in done:
            raise ValueError(f"Duplicate trial/condition: {key}")
        done[key] = row


def run(args):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    archive = json.loads(ARCHIVE.read_text())
    originals = args.study == "original"
    limit = args.limit or (30 if originals else 6)
    if limit > (30 if originals else 6):
        raise ValueError("Only 30 archived trials and six paired passages are defined")
    context = 4096 if originals else args.paired_context
    queries = original_queries(tok, archive, limit) if originals else paired_queries(tok, archive, limit, context)
    conds = ORIGINAL if originals else PAIRED
    args.output.parent.mkdir(parents=True, exist_ok=True)
    binary_sha = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    base = dict(schema_version=1, model=MODEL.name, study=args.study,
                binary_sha256=binary_sha, context=context)
    proc = None
    with args.output.open("a+b") as out:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = load_rows(out)
        if any(any(row.get(k) != v for k, v in base.items()) for row in done.values()):
            raise ValueError("Incompatible study, context, or engine in existing output")
        try:
            for ids, q, meta, archived in queries:
                prefix_text = " " + meta["pin"][:3]
                prefix_ids = encode(tok, prefix_text)
                if tok.decode(ids + prefix_ids) != tok.decode(ids) + prefix_text:
                    raise ValueError("Tokenizer failed to append exact space and target prefix")
                common = dict(**base, **meta, query_start=q, unforced_tokens=len(ids),
                              passage_sha256=hash_ids(ids[:q]), prompt_sha256=hash_ids(ids))
                for cond in conds:
                    supplied = cond.startswith("supplied_")
                    supplied_ids = prefix_ids if supplied else []
                    fields = intervention(cond, q, len(ids), len(supplied_ids))
                    prompt = ids + supplied_ids
                    record = dict(**common, condition=cond, supplied_text=prefix_text if supplied else "",
                                  supplied_ids=supplied_ids, intervention=fields, prompt_tokens=len(prompt))
                    key = meta["trial"], cond
                    if key in done:
                        if any(done[key].get(k) != v for k, v in record.items()):
                            raise ValueError(f"Resume metadata mismatch at {key}")
                        continue
                    if proc is None:
                        proc = subprocess.Popen([str(args.binary.resolve()), "--model-dir", str(MODEL),
                                                 "--shader-dir", str(SHADERS), "--max-ctx", str(context+32),
                                                 "--serve-stdio"], stdin=subprocess.PIPE,
                                                stdout=subprocess.PIPE, text=True, bufsize=1)
                        if proc.stdout.readline().strip() != "READY":
                            raise RuntimeError("Engine failed to issue READY")
                    generated, raw, ms, reused = ask(proc, tok, prompt, fields)
                    # Preserve archive-compatible decode separately. Score the actual
                    # continuation in context, retaining special tokens as visible text.
                    before = tok.decode(prompt, skip_special_tokens=False)
                    after = tok.decode(prompt+generated, skip_special_tokens=False)
                    if not after.startswith(before):
                        raise ValueError("Cannot isolate decoded continuation")
                    continuation = after[len(before):]
                    comparison = archived.get(ARCHIVED_CONDITIONS.get(cond))
                    result = dict(**record, input_ids=prompt, generated_ids=generated, generated_text=raw,
                                  continuation_text=continuation, prefill_ms=ms, restored_prefix_tokens=reused,
                                  archive_text_match=None if comparison is None else raw == comparison["generated_text"],
                                  **score(continuation, supplied, meta["pin"], meta["decoy_pin"]))
                    out.write((json.dumps(result, separators=(",", ":"))+"\n").encode())
                    out.flush()
                    os.fsync(out.fileno())
                    print(f"{args.study} {meta['trial']:02} {cond}: {raw!r} hit={result['hit']}", flush=True)
        finally:
            if proc is not None:
                proc.stdin.close()
                proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=("original", "paired"), required=True)
    p.add_argument("--output", type=pathlib.Path, required=True)
    p.add_argument("--binary", type=pathlib.Path, default=BINARY)
    p.add_argument("--limit", type=int, help="Number of original queries or paired passages")
    p.add_argument("--paired-context", type=int, default=2048)
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
