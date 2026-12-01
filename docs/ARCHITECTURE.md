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
│   ├── exp_hybrid_memory.py    # N=30 (4K) + N=3 (16K) ablations, 1K–32K sweep, 6x2K GDN decay dump
│   ├── exp_checkpoints.py      # 18-prompt + 6-passkey + 3-PPL + 3x1K decay sweep across 7 checkpoints
│   └── render_charts.py        # Generate docs/charts/01..06 via headless Chrome (2x Retina)
├── data/
│   ├── results_hybrid.json     # Raw multi-trial hybrid memory & decay results
│   └── results_checkpoints.json# Raw multi-prompt 7-checkpoint emergence results
├── docs/
│   ├── ARCHITECTURE.md
│   ├── EXPERIMENTS.md
│   ├── SOCIAL_THREAD.md
│   └── charts/                 # Minimal white-background 2x PNG charts (01..06)
└── Makefile
```

## Compute Shaders (`shaders/`)

`shaders/` contains **22 GLSL compute shaders** (`--target-env=vulkan1.3 -O`). The current optimized engine binds **19 SPIR-V pipelines** in `VkCtx::init`:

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

Three earlier bring-up kernels (`gdn_step.comp`, `residual_add.comp`, `swiglu.comp`) remain in `shaders/` superseded by the fused/batched paths.

## Lossless Speculative Decoding With Mutable GDN State

Unlike stateless transformers, Gated DeltaNet updates a persistent `[num_heads, head_k, head_v]` recurrent state matrix `S` (`~2 MiB` per layer in `2.7B`). Running a draft verification batch directly over persistent VRAM would corrupt `S` whenever any draft token is rejected.

`olmicro_vk` avoids state corruption in `shaders/gdn_batch.comp`:

1. **Snapshot the drafter:** `275M` drafts `K` tokens and saves its `8.4 MiB` GDN state snapshot after each step.
2. **Verify inside 16 KiB LDS (`write_state = 0`):** `2.7B` loads each layer's `S` into fast on-chip shared memory, runs all `K + 1` candidate tokens locally, and leaves global VRAM `S` untouched.
3. **Commit accepted prefix (`write_state = 1`):** Once target logits accept `a` draft tokens, a sub-`0.3 ms` commit pass replays only steps `0 .. a` into persistent VRAM, while `275M` restores snapshot `a`.

Verification confirms **`128 / 128` exact greedy parity** (`0` mismatches) against standalone `Olmicro-2.7B`.

## CLI & `--serve-stdio` JSON Reference

| CLI Flag | Purpose |
| :--- | :--- |
| `--model-dir <path>` | Target model directory (`config.json` + `model.safetensors`) |
| `--draft-dir <path>` | Optional speculative drafter model directory |
| `--spec-k <N>` | Draft tokens per speculative verify pass (default `5`) |
| `--shader-dir <path>` | Directory containing compiled `*.spv` shaders (default `shaders`) |
| `--max-ctx <N>` | KV cache allocation in tokens (default `4096`) |
| `--tokens <csv>` / `--tokens-file <path>` | Prompt token IDs |
| `--max-new <N>` | Maximum tokens to generate (default `64`) |
| `--temp <f>`, `--top-p <f>`, `--seed <N>` | Sampling controls (`temp 0` = greedy) |
| `--serve-stdio` | Line-delimited JSON stdin/stdout server mode |
| `--profile` | Print `VkQueryPool` per-kernel GPU breakdown and effective bandwidth |
| `--dump-logits`, `--out-bin <path>` | Dump logits binary for parity testing |
| `--eval-ppl` | Evaluate cross-entropy loss and perplexity over prompt tokens |
| `--dump-gdn-decay` | Dump per-layer, per-head mean gate decay `g` and token half-life |
| `--wipe-gdn-at <pos>` | Zero all 24 GDN states right after prefill position `<pos>` |
| `--ablate-attn-layer <L>` | Zero Full-Attention layer `<L>` output across prefill & decode |
| `--attn-window <W>` | Restrict Full Attention to the most recent `<W>` tokens |
| `--attn-window-from <pos>` | Activate `--attn-window` starting at position `<pos>` |

In `--serve-stdio` mode, each JSON request line accepts optional per-request overrides (`ablate_attn_layer`, `attn_window`, `attn_window_from`, `wipe_gdn_at`, defaulting to the CLI flags when omitted so ablation sweeps reuse one loaded model across hundreds of trials).
