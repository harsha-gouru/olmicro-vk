"""Repeat the suffix-token interventions in Ai2's PyTorch implementation."""
import argparse
import copy
import json
import os
from pathlib import Path
import time

import torch
import transformers
from tokenizers import Tokenizer
from transformers_plugin import register

from exp_phase_recall import MODEL, load_rows
from exp_shared_prefix import queries

CONDITIONS = {
    "baseline": (None, None),
    "L19_mute_output": (19, "mute"),
    "L14_mute_output": (14, "mute"),
    "L24_mute_output": (24, "mute"),
    "L19_suffix_values": (19, "value"),
    "L19_suffix_keys": (19, "key"),
    "L19_suffix_both": (19, "both"),
    "L19_prefix_values": (19, "prefix"),
    "L14_suffix_values": (14, "value"),
    "L24_suffix_values": (24, "value"),
}


def swap(tensor, a, b):
    # Ai2's cache axes are [batch, kv head, sequence position, channel].
    tensor[:, :, [a, b], :] = tensor[:, :, [b, a], :]


@torch.inference_mode()
def run(args):
    import fcntl
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    register()
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    rows = list(queries(tok))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a+b") as out:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = load_rows(out)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            str(MODEL), dtype=torch.float32, local_files_only=True).eval()
        assert next(model.parameters()).device.type == "cpu"
        for q in rows[:args.limit]:
            trial = q["trial"]
            if all((trial, name) in done for name in CONDITIONS):
                continue
            start = time.monotonic()
            ids = torch.tensor([q["input_ids"]], dtype=torch.long)
            state = model.model(input_ids=ids[:, :-1], use_cache=True).past_key_values
            a, b = q["target_suffix_position"], q["decoy_suffix_position"]
            target, foil = q["target_suffix_id"], q["decoy_suffix_id"]
            assert q["input_ids"][a] == target and q["input_ids"][b] == foil
            assert q["input_ids"][a-1] == q["input_ids"][b-1] == q["input_ids"][-1]
            for name, (layer, op) in CONDITIONS.items():
                if (trial, name) in done:
                    continue
                cache = copy.deepcopy(state)
                handle = None
                if op == "mute":
                    norm = model.model.layers[layer].post_attention_layernorm
                    handle = norm.register_forward_hook(lambda module, inputs, output: torch.zeros_like(output))
                elif op is not None:
                    assert cache.key_cache[layer].shape[-2] == ids.shape[1]-1
                    if op in ("key", "both"):
                        swap(cache.key_cache[layer], a, b)
                    if op in ("value", "both", "prefix"):
                        shift = int(op == "prefix")
                        swap(cache.value_cache[layer], a-shift, b-shift)
                try:
                    logits = model(input_ids=ids[:, -1:], past_key_values=cache,
                                   use_cache=True, logits_to_keep=1).logits[0, -1]
                finally:
                    if handle is not None:
                        handle.remove()
                top = int(logits.argmax())
                row = dict(study="torch_reference", trial=trial, condition=name, pair_id=q["pair_id"],
                           placement=q["placement"], prompt_sha256=q["prompt_sha256"], pin=q["pin"],
                           decoy_pin=q["decoy_pin"], target_suffix_id=target, decoy_suffix_id=foil,
                           first_token_id=top, first_token_text=tok.decode([top]), target_logit=float(logits[target]),
                           foil_logit=float(logits[foil]), period_logit=float(logits[tok.token_to_id(".")]),
                           target_minus_decoy=float(logits[target]-logits[foil]),
                           torch_version=str(torch.__version__), transformers_version=transformers.__version__,
                           dtype=str(logits.dtype), model_class=type(model).__name__)
                out.write((json.dumps(row, separators=(",", ":"))+"\n").encode())
                out.flush()
                os.fsync(out.fileno())
            print(f"Finished query {trial} in {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--limit", type=int, default=32, choices=range(1, 33))
    run(p.parse_args())
