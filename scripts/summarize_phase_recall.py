"""Validate complete experiments and summarize paired, deterministic outcomes."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

from exp_phase_recall import ORIGINAL, PAIRED, score
from exp_shared_prefix import LAYERS
from exp_pin_cache import OPS
from exp_pin_groups import conditions as group_conditions, select_group


def load(directory, name, conditions, trials):
    path = directory / (name + ".jsonl")
    if path.is_file():
        source = path.open()
    else:
        source = gzip.open(str(path) + ".gz", "rt")
    with source:
        rows = [json.loads(line) for line in source]
    indexed = {(r["trial"], r["condition"]): r for r in rows}
    expected = {(t, c) for t in range(1, trials + 1) for c in conditions}
    if len(rows) != len(indexed) or set(indexed) != expected:
        raise ValueError(f"{name} has incomplete or duplicate trials")
    return indexed


def phase_table(data, conditions):
    out = {}
    for cond in conditions:
        rows = [r for (t, c), r in data.items() if c == cond]
        unforced = not cond.startswith("supplied_")
        base = "baseline" if unforced else "supplied_baseline"
        matched = [(data[r["trial"], base]["hit"], r["hit"]) for r in rows]
        for r in rows:
            strict = score(r["continuation_text"], not unforced, r["pin"], r["decoy_pin"])
            assert all(r[k] == v for k, v in strict.items())
        out[cond] = dict(n=len(rows), exact=sum(r["hit"] for r in rows),
                         prefix=sum(r["prefix3_hit"] is True for r in rows) if unforced else None,
                         foil=sum(r["decoy_hit"] is True for r in rows),
                         extra_digits=sum(r["target_with_extra_digits"] for r in rows),
                         lost=sum(a and not b for a, b in matched),
                         gained=sum(b and not a for a, b in matched),
                         archive_agree=sum(r["archive_text_match"] is True for r in rows),
                         cache_hits=sum(r.get("restored_prefix_tokens", 0) > 0 for r in rows))
    return out


def shared_table(shared):
    result = {}
    for place in ("far", "near"):
        result[place] = {}
        for cond in LAYERS:
            rows = [r for r in shared.values() if r["placement"] == place and r["condition"] == cond]
            assert len(rows) == 16
            intact = [shared[r["trial"], "baseline"] for r in rows]
            result[place][cond] = dict(n=len(rows), next_target=sum(r["first_token_hit"] for r in rows),
                                       next_foil=sum(r["first_token_decoy"] for r in rows),
                                       strict=sum(r["hit"] for r in rows),
                                       unchanged=sum(r["first_token_id"] == b["first_token_id"] for r,b in zip(rows,intact)),
                                       distance=[min(r["distance"] for r in rows), max(r["distance"] for r in rows)])
    return result


def cache_table(cache, shared):
    result = {}
    for t in range(1, 33):
        r = cache[t, "baseline"]
        for key in ("pin", "decoy_pin", "input_ids", "conditioning_position"):
            assert r[key] == shared[t, "baseline"][key]
        assert r["first_token_id"] == r["gpu_baseline_id"] == shared[t, "baseline"]["first_token_id"]
    for place in ("far", "near", "all"):
        result[place] = {}
        for cond in OPS:
            rows = [r for r in cache.values() if r["condition"] == cond and (place == "all" or r["placement"] == place)]
            base = [cache[r["trial"], "baseline"] for r in rows]
            is_target = [r["first_token_id"] == r["target_suffix_id"] for r in rows]
            is_foil = [r["first_token_id"] == r["decoy_suffix_id"] for r in rows]
            margin_changes = [r["target_minus_decoy"] - b["target_minus_decoy"] for r,b in zip(rows, base)]
            result[place][cond] = dict(n=len(rows), target=sum(is_target), foil=sum(is_foil),
                correct_to_foil=sum(b["first_token_id"] == b["target_suffix_id"] and foil for b,foil in zip(base,is_foil)),
                retained_top=sum(b["first_token_id"] == r["first_token_id"] for b,r in zip(base,rows)),
                median_target_minus_foil=median(r["target_minus_decoy"] for r in rows),
                median_paired_margin_change=median(margin_changes), max_abs_logit_delta=max(r["max_abs_logit_delta"] for r in rows))
    return result


def compare_torch(cache, torch_rows):
    result = {}
    for name in OPS:
        pairs = [(cache[t, name], torch_rows[t, name]) for t in range(1, 33)]
        assert all(g["prompt_sha256"] == r["prompt_sha256"] for g,r in pairs)
        for g,r in pairs:
            assert (g["target_suffix_id"], g["decoy_suffix_id"]) == (r["target_suffix_id"], r["decoy_suffix_id"])
        result[name] = dict(n=len(pairs), same_top=sum(g["first_token_id"] == r["first_token_id"] for g,r in pairs),
            torch_target=sum(r["first_token_id"] == r["target_suffix_id"] for _,r in pairs),
            torch_foil=sum(r["first_token_id"] == r["decoy_suffix_id"] for _,r in pairs),
            max_abs_target_foil_margin_difference=max(abs(g["target_minus_decoy"]-r["target_minus_decoy"]) for g,r in pairs))
    return result


def redirects_by_order(rows):
    parts = defaultdict(list)
    for row in rows:
        earlier = row["target_suffix_position"] < row["decoy_suffix_position"]
        parts["earlier" if earlier else "later"].append(row)
    return {key: dict(n=len(group), foil=sum(r["first_token_id"] == r["decoy_suffix_id"] for r in group))
            for key, group in parts.items()}


def summarize_groups(directory):
    discovery = load(directory, "group_discovery", group_conditions(), 32)
    winner, discovery_stats = select_group(discovery)
    held = load(directory, "group_confirmation", group_conditions(winner), 32)
    held_vk = load(directory, "group_vulkan", group_conditions(winner), 32)
    assert {r["selected_group"] for r in held.values()} == {winner}
    assert not {r["supplied_prefix"] for r in held.values()} & {r["supplied_prefix"] for r in discovery.values()}
    outcomes = {}
    for name in group_conditions(winner):
        rows = [r for (_, c), r in held.items() if c == name]
        intact = [held[r["trial"], "baseline"] for r in rows]
        outcomes[name] = dict(n=len(rows), target=sum(r["first_token_id"] == r["target_suffix_id"] for r in rows),
            foil=sum(r["first_token_id"] == r["decoy_suffix_id"] for r in rows),
            correct_to_foil=sum(b["first_token_id"] == b["target_suffix_id"] and r["first_token_id"] == r["decoy_suffix_id"] for b,r in zip(intact,rows)),
            changed_top=sum(b["first_token_id"] != r["first_token_id"] for b,r in zip(intact,rows)),
            median_paired_margin_drop=median(b["target_minus_decoy"]-r["target_minus_decoy"] for b,r in zip(intact,rows)))
        comparison = [held_vk[r["trial"], name] for r in rows]
        assert all(r["prompt_sha256"] == v["prompt_sha256"] and r["selected_group"] == v["selected_group"] for r,v in zip(rows,comparison))
        outcomes[name]["vulkan_cpu_same_top"] = sum(r["first_token_id"] == v["first_token_id"] for r,v in zip(rows,comparison))
    return dict(winner=winner, discovery=discovery_stats, confirmation=outcomes,
                swap_all_by_order=redirects_by_order(r for r in held.values() if r["condition"] == "swap_all"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    original = load(args.directory, "original", ORIGINAL, 30)
    paired = load(args.directory, "paired", PAIRED, 12)
    shared = load(args.directory, "shared_prefix", LAYERS, 32)
    cache = load(args.directory, "cache_swap", OPS, 32)
    torch_rows = load(args.directory, "torch_reference", OPS, 32)
    for t in range(1, 13, 2):
        a, b = paired[t, "baseline"], paired[t+1, "baseline"]
        assert a["passage_sha256"] == b["passage_sha256"] and a["pin"] == b["decoy_pin"]
    for r in shared.values():
        assert r["input_ids"][r["target_suffix_position"]] == r["target_suffix_id"]
        assert r["input_ids"][r["decoy_suffix_position"]] == r["decoy_suffix_id"]
    results = dict(original=phase_table(original, ORIGINAL), paired=phase_table(paired, PAIRED),
                   shared=shared_table(shared), cache=cache_table(cache, shared), torch=compare_torch(cache, torch_rows))
    paired_positions = defaultdict(Counter)
    for r in paired.values():
        if r["hit"]:
            paired_positions[r["condition"]][r["target_record_position"]] += 1
    results["paired_hits_by_position"] = dict(paired_positions)
    results["groups"] = summarize_groups(args.directory)
    results["discovery_swap_all_by_order"] = redirects_by_order(r for r in cache.values() if r["condition"] == "L19_suffix_values")
    (args.directory / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
