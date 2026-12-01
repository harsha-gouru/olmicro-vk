# Reproducing Experiments & Benchmarks

All experiment scripts live in `scripts/` and expect `./olmicro_vk` built via `make`.

## 1. Parity Verification vs. CPU PyTorch

Requires `torch`, `transformers`, `tokenizers`, `safetensors`, and `huggingface_hub` in a local Python venv:

```bash
python3 scripts/verify_parity.py   # 32/32 greedy parity on 275M vs CPU PyTorch
python3 scripts/verify_2_7b.py     # Greedy parity on 2.7B vs CPU PyTorch
python3 scripts/verify_spec.py     # 128/128 lossless speculative parity (2.7B + 275M)
```

## 2. GPU Profiling (`VkQueryPool`)

```bash
./olmicro_vk \
  --model-dir models/olmicro-2.7b-base \
  --shader-dir shaders \
  --tokens 1,315,672 \
  --max-new 64 \
  --temp 0 \
  --profile
```

Add `--draft-dir models/olmicro-275m-base --spec-k 8` to measure speculative decode throughput.

## 3. Hybrid Memory & `739418`-Style Robustness Sweep (`Olmicro-2.7B`)

`scripts/exp_hybrid_memory.py` uses a persistent `--serve-stdio` session to run:
- **6 × 2,048-token GDN decay dumps** across systems prose, Python code, science prose, facility logs, math optimization, and technical dialogue (computing non-extrapolated `g^1000` and `g^2000` retention plus domain medians)
- **30 independent 4K trials** (`10` seeded random 6-digit PINs × `3` depths `[10%, 50%, 85%]` across `3` filler corpora & templates) × all **9 ablation conditions** (`270` runs)
- **3 confirmation trials at 16K** (`15% / 50% / 85%` depth) × `5` conditions (`baseline`, `wipe_all_24_gdn`, `blind_attn_win64`, `ablate_attn_L19`, `ablate_attn_L24`)
- **Context length sweep** (`1K`, `4K`, `8K`, `16K` × `3` trials; `32K` × `1` trial)

```bash
python3 scripts/exp_hybrid_memory.py
```

Writes raw trial-by-trial JSON and summary tables to `data/results_hybrid.json`.

## 4. Checkpoint Emergence Suite (`Olmicro-275M`)

Download intermediate Stage 1–2 snapshots and run all 7 checkpoints across `6` facts, `6` math problems, `6` Python completions (strict word-boundary scoring), `6` passkeys (`3` PINs at `2K` & `10K`), `3` perplexity passages, and `3 × 1,024`-token GDN decay runs:

```bash
python3 scripts/download_ckpts.py
python3 scripts/exp_checkpoints.py
```

Writes `data/results_checkpoints.json`.

## 5. Regenerating Charts (`docs/charts/01..06`)

Reads `data/results_hybrid.json` and `data/results_checkpoints.json` and renders all 6 minimal white-background PNGs at 2× Retina via local headless Google Chrome:

```bash
python3 scripts/render_charts.py
```
