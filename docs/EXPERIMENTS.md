# Reproducing Experiments & Benchmarks

All experiment scripts live in `scripts/` and assume `./olmicro_vk` has been built via `make`.

## 1. Parity Verification vs. CPU PyTorch

Requires `torch`, `transformers`, `tokenizers`, `safetensors`, and `huggingface_hub` in a local Python virtual environment (`uv venv .verify-venv` recommended).

```bash
# Exact 32-token parity on 275M
python3 scripts/verify_parity.py

# Parity on 2.7B standalone
python3 scripts/verify_2_7b.py

# 128-token speculative parity (2.7B target + 275M draft, K=5)
python3 scripts/verify_spec.py
```

Expected output: `0` mismatched greedy tokens across standalone and speculative runs.

## 2. GPU Profiling (`VkQueryPool`)

Measure standalone decode throughput, kernel-level breakdown, and effective memory bandwidth:

```bash
./olmicro_vk \
  --model-dir models/olmicro-2.7b-base \
  --shader-dir shaders \
  --tokens 1,315,672 \
  --max-new 64 \
  --temp 0 \
  --profile
```

Add `--draft-dir models/olmicro-275m-base --spec-k 8` to benchmark speculative decoding.

## 3. Hybrid Memory & `739418` Ablation Study

Runs:
- Baseline passkey sweep (`739418` at 25% depth across `1K, 4K, 8K, 16K, 32K`)
- Zeroing all 24 GDN states right before the query (`--wipe-gdn-at`)
- Blinding all 6 Full-Attention layers beyond 64 tokens (`--attn-window 64`)
- Single-layer attention knockouts (`--ablate-attn-layer` on `4, 9, 14, 19, 24, 29`)
- Per-head GDN gate decay & token half-life dump across all `24 × 16 = 384` heads (`--dump-gdn-decay`)

```bash
python3 scripts/exp_hybrid_memory.py
```

Writes raw measured JSON to `data/results_hybrid.json`.

## 4. Checkpoint Emergence Study (`Olmicro-275M`)

Download the 6 intermediate Stage 1–2 snapshots (Stage 3 final matches `allenai/olmicro-275m-base`), then evaluate all 7 checkpoints across fact/code/math prompts, `2K` & `10K` passkey tests, WikiText perplexity, and GDN decay horizons:

```bash
python3 scripts/download_ckpts.py
python3 scripts/exp_checkpoints.py
```

Writes raw measured JSON to `data/results_checkpoints.json`.

## 5. Regenerating the Charts (`docs/charts/01..06`)

Reads `data/results_hybrid.json` and `data/results_checkpoints.json` and renders all 6 minimal white-background PNGs at 2× Retina via headless Google Chrome (macOS path configured in `scripts/render_charts.py`):

```bash
python3 scripts/render_charts.py
```
