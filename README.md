# olmicro_vk

I wanted to actually understand AllenAI's **[Olmicro](https://allenai.org/papers/olmicro)** (`275M` to `2.7B`) from the bare metal up on an **AMD Radeon AI PRO R9700 (32 GB)**—without installing PyTorch, Triton, or ROCm.

So I wrote a standalone C++17 + Vulkan 1.3 inference engine (`22` GLSL compute shaders in `shaders/`, `19` bound in the optimized forward pass) that loads Hugging Face `.safetensors` directly, added a GPU profiler and lossless speculative decoding, and then used the fast engine to poke around inside Olmicro's hybrid memory and training checkpoints.

Here is what came out of it, in plain English.

---

## First: How Olmicro's Hybrid Memory Works

Most LLMs use full attention in every layer. That remembers everything perfectly, but memory grows with every single word you feed it.

Olmicro mixes two memory systems in a **4:1 ratio** inside `Olmicro-2.7B`:

- **24 Gated DeltaNet (GDN) layers ("scratchpads"):** Each layer keeps one fixed-size `2 MB` scratchpad. On every token, a learned gate decides what to fade out (*decay*) and what new detail to write (*delta*). Memory stays flat even at `32K` tokens, though old details blur over time.
- **6 Full-Attention layers ("lookback"):** Every 5th layer (`4, 9, 14, 19, 24, 29`) is normal attention with a KV cache that can reach back and copy exact text verbatim.
- **NoPE (No Positional Encodings):** Instead of stamping RoPE position markers onto words, Olmicro drops positional encodings completely—relying on the sequential GDN layers for word order.

---

## 1. Hiding a Secret Number Deep in a Prompt (`739418`)

To see whether exact recall actually lives in the GDN scratchpads or in Full Attention, we kept the test dead simple.

We invented a random, made-up 6-digit PIN (**`739418`**)—something the model could never guess from its training data—and hid it 25% of the way inside huge filler documents from **`1K` to `32K` tokens** long. Then, at the very end, we asked `Olmicro-2.7B` to finish `"the secret launch code for Vault-9 is"`.

Turns out recall is **100% (`5/5`) all the way through `32K` tokens**. Then we started shutting off pieces of the model's brain right before the question:

- **Erase all 24 GDN scratchpads to zero:** It *still* prints **`739418`** cleanly at both `4K` and `16K` tokens. Only the general document tone right afterward gets hallucinated.
- **Blind the 6 Full-Attention layers beyond the last 64 tokens:** Recall breaks completely (`"9. As recorded..."`), even though all 24 GDN scratchpads are untouched.
- **Turn off just ONE Full-Attention layer (`Layer 19`) out of 30 total layers:** Recall breaks halfway through the number and prints **`"739."`**, while turning off any of the other 5 attention layers (`L4, L9, L14, L24, L29`) individually still gets all six digits.

![How We Tested Where Exact Memory Lives](docs/charts/03_pin_memory_test.png)

![100% Recall Through 32K and Layer 19 Knockout](docs/charts/04_all_attention_layers.png)

Looking inside all **384 GDN scratchpad heads (`24 layers × 16 heads`)** shows how the model splits up forgetting speeds on its own:

- **`167 / 384` fast resetters (`< 10` tokens):** Clear out almost immediately to track punctuation and local syntax.
- **Phrase buffers (`15.5` token median):** Hold the current clause, variable name, or line of code.
- **Sparse long anchors (up to `67,108` tokens):** A tiny handful of early-layer heads (`Layer 3 H8 = 67k`, `Layer 1 H2 = 30k`, `Layer 10 H2 = 3.7k`) barely decay at all, acting like topic registers across huge documents.

![How Fast Each GDN Scratchpad Head Forgets](docs/charts/05_gdn_memory_horizons.png)

---

## 2. Watching `Olmicro-275M` Wake Up Across Training

AllenAI published **1,707 training checkpoints** without teacher distillation. Running the same perplexity text, math/fact/code prompts, `10K` passkey probe, and GDN half-life dump across **7 snapshots** (`Step 0` to `622.5B` tokens) gives a clear timeline of what clicks when:

- **By `Step 5k` (`13.1B` tokens):** Even though Stage 1 was only trained on `8K` windows, NoPE already generalizes cleanly to a **`10K` passkey**.
- **After Stage 2 mid-training (`522.5B` tokens):** Word arithmetic and clean Python recursion lock in (`2.5 hrs @ 60 mph` jumps from `180 miles` to exact **`150 miles`**).
- **In Stage 3 `64K` extension (`622.5B` tokens):** The median GDN head barely moves (`11.0 → 11.7` tokens), while the longest GDN head stretches **`8.2×` (`4,133 → 34,076` tokens)**.

![Checkpoint Emergence Timeline](docs/charts/06_checkpoint_emergence.png)

---

## 3. Running It Without ROCm — And Breaking `126 tok/s`

On our first Vulkan run, `olmicro-275m-base` got **`107.4 tok/s`** even though GPU timestamps showed **`1.52 ms`** (`656 tok/s`) on the card. Over **83% of the step time (`7.78 ms`)** was just the CPU reading `401 KB` of logits over uncached PCIe BAR memory to pick the max token.

Moving `argmax` into a 2-pass GPU shader (reading back **4 bytes** instead of `401 KB`), fusing norms/residuals, and adding wave32 `subgroupClusteredAdd` matmuls jumped `275M` to **`596.1 tok/s` (`5.55×`)**, matching CPU PyTorch `32/32` greedy tokens.

For `Olmicro-2.7B`, every single BF16 decode step streams `5.07 GB` of weights, putting the `640 GB/s` hardware memory ceiling at **`126 tok/s`**. Standalone `2.7B` runs at **`91.0 tok/s` (`462.8 GB/s` effective bus bandwidth)**. Using **`275M` (`596 tok/s`) as a speculative drafter**—with `2.7B` verifying inside 16 KiB LDS shared memory so rejected tokens never dirty the GDN scratchpads—pushes `2.7B` past its dense ceiling to **`187.6 tok/s` on code (`128/128` exact greedy match)**.

![Decode Throughput and Speculative Decoding](docs/charts/01_vulkan_speedup.png)

![Where 10.95 ms per Token Goes](docs/charts/02_gpu_time_breakdown.png)

---

## Quick Start

### 1. Build Engine & Compile Shaders

Requires a Vulkan 1.3 ICD driver (tested on Mesa `RADV GFX1201`), `g++` (C++17), `glslc`, and Vulkan headers/loader (`libvulkan`):

```bash
make
```

This compiles all GLSL compute shaders in `shaders/*.comp` into SPIR-V (`shaders/*.spv`) and builds `./olmicro_vk`.

### 2. Download Weights & Verify Exact Parity

```bash
python3 scripts/download_model.py --model allenai/olmicro-275m-base
python3 scripts/download_model.py --model allenai/olmicro-2.7b-base

# Greedy token-by-token parity vs CPU PyTorch
python3 scripts/verify_parity.py
python3 scripts/verify_2_7b.py
python3 scripts/verify_spec.py
```

### 3. Run Inference or OpenAI-Compatible HTTP Server

```bash
# Speculative decoding stdio/HTTP server (port 8089 by default)
python3 scripts/server.py \
  --model-dir models/olmicro-2.7b-base \
  --draft-dir models/olmicro-275m-base \
  --spec-k 4
```

### 4. Reproduce Charts & Experiments

All raw benchmark & ablation data lives in [`data/`](data/), and every figure above is generated deterministically from HTML/SVG + headless Chrome via [`scripts/render_charts.py`](scripts/render_charts.py).

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Repo layout, shader pipeline map, 16 KiB LDS verify design, and CLI flags
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) — Exact commands to reproduce the `739418` ablations, 384-head dump, and 7-checkpoint study
- [`docs/SOCIAL_THREAD.md`](docs/SOCIAL_THREAD.md) — Ready-to-post thread & summary matching `docs/charts/01`–`06`

## License

MIT — see [`LICENSE`](LICENSE).
