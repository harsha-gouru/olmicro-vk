# Architecture & Vulkan Engine Internals

`olmicro_vk` is a standalone C++17 + Vulkan 1.3 compute engine targeting Hugging Face `.safetensors` BF16 checkpoints directly on Mesa RADV (`GFX1201` / RDNA 4) with zero PyTorch or ROCm dependencies.

## Repository Layout

```text
olmicro-vk/
├── src/
│   ├── olmicro_vk.cpp          # Safetensors loader, Vulkan graph builder, spec decode, ablation hooks
│   └── vk_abi.h                # Vulkan helpers, push-constant structs, JSON parser, buffer descriptors
├── shaders/                    # 22 GLSL compute kernels compiled to SPIR-V by glslc
├── scripts/
│   ├── download_model.py       # Download allenai/olmicro-* weights & verify SHA256SUMS
│   ├── download_ckpts.py       # Download intermediate 275M Stage 1–3 training checkpoints
│   ├── verify_parity.py        # 32-token parity check (olmicro-275m-base vs CPU torch)
│   ├── verify_2_7b.py          # Parity check (olmicro-2.7b-base vs CPU torch)
│   ├── verify_spec.py          # 128-token speculative parity check (2.7B + 275M vs standalone 2.7B)
│   ├── server.py               # Lightweight OpenAI-style /v1/completions & /health wrapper
│   ├── exp_hybrid_memory.py    # 1K–32K passkey sweep, GDN/Attention ablations, 384-head decay dump
│   ├── exp_checkpoints.py      # Evaluate 7 checkpoints across prompts, passkeys, PPL, GDN half-lives
│   └── render_charts.py        # Generate docs/charts/01..06 via headless Chrome (2x Retina)
├── data/
│   ├── results_hybrid.json     # Measured Part 2 hybrid memory & ablation results
│   └── results_checkpoints.json# Measured Part 3 7-checkpoint emergence results
├── docs/
│   ├── ARCHITECTURE.md
│   ├── EXPERIMENTS.md
│   ├── SOCIAL_THREAD.md
│   └── charts/                 # Minimal white-background 2x PNG charts (01..06)
└── Makefile
```

## Compute Shaders (`shaders/`)

`shaders/` contains **22 GLSL compute shaders** (`--target-env=vulkan1.3 -O`). The current optimized forward and batched verify engine binds **19 SPIR-V pipelines** in `VkCtx::init`:

| Pipeline / Kernel | Role |
| :--- | :--- |
| `embed_rmsnorm.comp`, `embed_rmsnorm_batch.comp` | Token embedding gather + initial RMSNorm (single & batched) |
| `rmsnorm.comp`, `rmsnorm_gated.comp` | Pre-MLP / attention norms and per-head gated GDN output norm |
| `post_norm_resadd.comp`, `post_norm_resadd_batch.comp` | Fused post-norm + residual accumulate (single & batched) |
| `matvec_bf16.comp`, `mat_bf16_batch.comp` | Wave32 `subgroupClusteredAdd` BF16 weight projections |
| `matvec_swiglu_bf16.comp`, `mat_swiglu_bf16_batch.comp` | Fused gate+up MLP projection + SiLU multiply (`SwiGLU`) |
| `short_conv_step.comp`, `short_conv_batch.comp` | Causal depthwise 1D convolution (`kernel=4`) for GDN inputs |
| `gdn_batch.comp` | LDS-backed (`16 KiB`) multi-step GDN recurrence + optional state write |
| `kv_store.comp`, `kv_store_batch.comp` | Write NoPE K/V vectors into Full-Attention KV cache |
| `attn_decode.comp`, `attn_verify_batch.comp` | Causal grouped-query Full Attention with optional `--attn-window` mask |
| `argmax_stage1.comp`, `argmax_stage2.comp` | 2-pass GPU argmax returning a 4-byte token ID (eliminates 401 KB PCIe BAR readback) |

Three additional baseline/unfused GLSL kernels (`gdn_step.comp`, `residual_add.comp`, `swiglu.comp`) remain in `shaders/` from the initial pre-fusion bring-up.

## Lossless Speculative Decoding With Mutable GDN State

Unlike stateless transformers, Gated DeltaNet updates a persistent `[num_heads, head_k, head_v]` recurrent state matrix `S` (`~2 MiB` per layer in `2.7B`). Simply running a speculative batch forward would corrupt `S` whenever any draft token is rejected.

`olmicro_vk` solves this cleanly in `shaders/gdn_batch.comp`:

1. **Snapshot the drafter:** `275M` drafts `K` tokens and saves its tiny `8.4 MiB` GDN state snapshot after each step.
2. **Verify without touching VRAM state (`write_state = 0`):** `2.7B` loads each layer's current `S` into fast **16 KiB GPU Shared Memory (LDS)**, runs all `K + 1` candidate tokens locally, and keeps global VRAM `S` untouched.
3. **Commit only accepted prefix (`write_state = 1`):** Once the target logits confirm `a` accepted draft tokens, a sub-`0.3 ms` commit pass replays only steps `0 .. a` into persistent VRAM state, while `275M` restores snapshot `a`.

Verification across code, math, and prose prompts confirms **`128/128` exact token match** (`0` mismatches) against standalone greedy `Olmicro-2.7B`.

## CLI Reference (`./olmicro_vk`)

All supported flags verified in `src/olmicro_vk.cpp`:

| Flag | Purpose |
| :--- | :--- |
| `--model-dir <path>` | Target model directory containing `config.json` and `model.safetensors` |
| `--draft-dir <path>` | Optional speculative drafter model directory (e.g., `olmicro-275m-base`) |
| `--spec-k <N>` | Number of speculative draft tokens per verify step (default `5`) |
| `--shader-dir <path>` | Directory containing compiled `*.spv` shaders (default `shaders`) |
| `--max-ctx <N>` | KV cache context allocation in tokens (default `4096`) |
| `--tokens <csv>` | Comma-separated prompt token IDs |
| `--tokens-file <path>` | File containing prompt token IDs (used for long 4K–32K prompts) |
| `--max-new <N>` | Maximum new tokens to generate (default `64`) |
| `--temp <f>`, `--top-p <f>`, `--seed <N>` | Sampling controls (`temp 0` = greedy) |
| `--serve-stdio` | Line-delimited JSON stdin/stdout server mode (used by `scripts/server.py`) |
| `--profile` | Print per-kernel `VkQueryPool` GPU breakdown and effective bandwidth |
| `--dump-logits`, `--out-bin <path>` | Dump raw BF16/FP32 logits binary for parity testing |
| `--eval-ppl` | Compute token cross-entropy loss and perplexity over `--tokens` |
| `--dump-gdn-decay` | Dump per-layer, per-head mean decay factor `g` and token half-life JSON |
| `--wipe-gdn-at <pos>` | Zero all GDN recurrent states right after prefill position `<pos>` |
| `--ablate-attn-layer <L>` | Zero the residual contribution of Full-Attention layer `L` |
| `--attn-window <W>` | Restrict Full Attention to only the most recent `<W>` tokens |
| `--attn-window-from <pos>` | Activate `--attn-window` starting from sequence position `<pos>` |
