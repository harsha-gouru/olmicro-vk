#!/usr/bin/env python3
"""Select one L19 KV group on discovery PINs and test that frozen choice on fresh PINs."""

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
from statistics import median

from exp_phase_recall import MODEL, load_rows
from exp_shared_prefix import SEED, queries


LAYER = 19
GROUPS = tuple(range(8))
HOLDOUT_SEED = 20261202
RULE = "Largest median intact-minus-swap target-minus-foil logit margin among intact-correct discovery queries; ties choose the lowest KV group index."


def designs(tok):
    discovery = list(queries(tok, SEED))
    old_prefix = {q["supplied_prefix"] for q in discovery}
    old_pins = {q["pin"] for q in discovery}
    seed = HOLDOUT_SEED
    while True:
        holdout = list(queries(tok, seed))
        if not any(q["supplied_prefix"] in old_prefix or q["pin"] in old_pins for q in holdout):
            return discovery, holdout, seed
        seed += 1


def conditions(selected=None):
    ops = {"baseline": ((), False), "swap_all": (GROUPS, False)}
    if selected is None:
        ops.update({f"swap_group_{g}": ((g,), False) for g in GROUPS})
    else:
        ops.update({"selected_only": ((selected,), False),
                    "except_selected": (tuple(g for g in GROUPS if g != selected), False),
                    "selected_keys_and_values": ((selected,), True)})
    return ops


def select_group(rows):
    intact = {trial:r for (trial,c),r in rows.items() if c == "baseline"}
    correct = [t for t,r in intact.items() if r["first_token_id"] == r["target_suffix_id"]]
    if not correct:
        raise ValueError("No intact-correct discovery queries for group selection")
    stats = []
    for g in GROUPS:
        changed = {t:rows[t, f"swap_group_{g}"] for t in intact}
        drops = [intact[t]["target_minus_decoy"] - changed[t]["target_minus_decoy"] for t in correct]
        stats.append(dict(group=g, median_drop=median(drops), n=len(intact), intact_correct=len(correct),
                          target=sum(r["first_token_id"] == r["target_suffix_id"] for r in changed.values()),
                          foil=sum(r["first_token_id"] == r["decoy_suffix_id"] for r in changed.values()),
                          flipped_to_foil=sum(changed[t]["first_token_id"] == changed[t]["decoy_suffix_id"] for t in correct)))
    winner = max(stats, key=lambda s: (s["median_drop"], -s["group"]))["group"]
    return winner, stats


def run_phase(path, model, tok, prompts, common, selected):
    import torch
    from verify_phase_torch import swap

    ops = conditions(selected)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as out:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = load_rows(out)
        allowed = {(q["trial"], name) for q in prompts for name in ops}
        if done.keys() - allowed:
            raise ValueError(f"Unexpected trials or conditions in {path}")
        for q in prompts:
            trial, ids = q["trial"], q["input_ids"]
            a, b = q["target_suffix_position"], q["decoy_suffix_position"]
            target, foil = q["target_suffix_id"], q["decoy_suffix_id"]
            if (ids[a], ids[b], ids[a-1], ids[b-1]) != (target, foil, ids[-1], ids[-1]):
                raise ValueError("Incorrect shared prefix or source locations")
            state = None
            for cond, (groups, include_keys) in ops.items():
                row = {k:v for k,v in q.items() if k != "input_ids"}
                row.update(common, selected_group=selected, condition=cond, groups=list(groups),
                           swap_keys=include_keys, swap_values=bool(groups))
                key = trial, cond
                if key in done:
                    if any(done[key].get(k) != v for k,v in row.items()):
                        raise ValueError(f"Resume metadata mismatch at {key}")
                    continue
                if state is None:
                    inp = torch.tensor([ids], dtype=torch.long)
                    state = model.model(input_ids=inp[:, :-1], use_cache=True).past_key_values
                    for tensor in (state.key_cache[LAYER], state.value_cache[LAYER]):
                        if tensor.ndim != 4 or tuple(tensor.shape[:3]) != (1,len(GROUPS),len(ids)-1):
                            raise ValueError(f"Unexpected layer {LAYER} cache layout {tuple(tensor.shape)}")
                cache = copy.deepcopy(state)
                for g in groups:
                    # A basic slice is a view into precisely one KV group's stored slots.
                    swap(cache.value_cache[LAYER][:,g:g+1], a, b)
                    if include_keys:
                        swap(cache.key_cache[LAYER][:,g:g+1], a, b)
                logits = model(input_ids=inp[:, -1:], past_key_values=cache,
                               use_cache=True, logits_to_keep=1).logits[0,-1]
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("Nonfinite logits")
                top = int(logits.argmax())
                row.update(first_token_id=top, first_token_text=tok.decode([top]), top_logit=float(logits[top]),
                           target_logit=float(logits[target]), foil_logit=float(logits[foil]),
                           target_minus_decoy=float(logits[target])-float(logits[foil]))
                out.write((json.dumps(row, separators=(",", ":"))+"\n").encode())
                out.flush()
                os.fsync(out.fileno())
                done[key] = row
            if state is not None:
                print(f"{common['phase']} {trial:02}/{len(prompts)}", flush=True)
        return done


def run(args):
    import torch
    import transformers
    from tokenizers import Tokenizer
    from transformers_plugin import register

    if args.discovery.resolve() == args.confirmation.resolve() or args.threads < 1:
        raise ValueError("Use separate discovery/confirmation files and a positive CPU thread count")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    register()
    tokenizer = MODEL / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer))
    discovery, holdout, seed = designs(tok)
    model = transformers.AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32,
                                                              local_files_only=True).eval()
    if (next(model.parameters()).device.type != "cpu" or model.config.num_attention_heads != 16 or
            model.config.num_key_value_heads != len(GROUPS)):
        raise ValueError("Expected CPU model with 16 attention heads sharing eight KV groups")
    common = dict(study="pin_groups", schema_version=1, model=MODEL.name, layer=LAYER,
                  query_heads_per_kv_group=2, selection_rule=RULE, dtype="float32", cpu_threads=args.threads,
                  torch_version=str(torch.__version__), transformers_version=transformers.__version__,
                  model_class=type(model).__name__, tokenizer_sha256=hashlib.sha256(tokenizer.read_bytes()).hexdigest())
    with torch.inference_mode():
        results = run_phase(args.discovery, model, tok, discovery, dict(common, phase="discovery", seed=SEED), None)
        selected, stats = select_group(results)
        print(json.dumps(dict(selection_rule=RULE, selected_group=selected, discovery_group_counts=stats)), flush=True)
        held_common = dict(common, phase="confirmation", seed=seed, initial_seed=HOLDOUT_SEED,
                           discovery_sha256=hashlib.sha256(args.discovery.read_bytes()).hexdigest())
        run_phase(args.confirmation, model, tok, holdout, held_common, selected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--discovery", type=Path, required=True)
    p.add_argument("--confirmation", type=Path, required=True)
    p.add_argument("--threads", type=int, default=6)
    run(p.parse_args())
