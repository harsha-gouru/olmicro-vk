# olmicro_vk

I wanted to take apart AllenAI's **[Olmicro](https://allenai.org/papers/olmicro)** (`275M` to `2.7B`) on an **AMD Radeon AI PRO R9700 (32 GB)** without installing PyTorch, Triton, or ROCm.

So I wrote a standalone C++17 + Vulkan 1.3 inference engine (`22` GLSL compute shaders in `shaders/`, `19` bound in the optimized forward pass) that loads Hugging Face `.safetensors` directly, added a GPU profiler and lossless speculative decoding, and then ran multi-trial ablations inside the model's hybrid memory and training checkpoints.

---

## How Olmicro's Hybrid Memory Works

Instead of running full quadratic attention in every layer, `Olmicro-2.7B` mixes two memory systems in a **4:1 ratio**:

- **24 Gated DeltaNet (GDN) layers ("scratchpads"):** Each layer updates a fixed-size `2 MB` state matrix (`[16, 128, 128]`). A learned gate decides on every token how much of the state to fade out (*decay*) and what to write (*delta*). State stays constant regardless of context length.
- **6 Full-Attention layers ("lookback"):** Every 5th layer (`4, 9, 14, 19, 24, 29`) uses standard causal attention with a KV cache that can copy exact strings verbatim.
- **NoPE (No Positional Encodings):** Olmicro drops RoPE position embeddings entirely, relying on the sequential GDN layers for word ordering.

---

## 1. Hiding Random PINs Deep in Long Prompts (`N = 30` at 4K, `N = 3` at 16K)

To test where exact verbatim recall lives without guessing from pretraining data, we generated **10 random 6-digit PINs** and hid them at **3 depths (`10%`, `50%`, `85%`)** across **3 filler domains** (facility logs, systems/science prose, software ops reports) and 3 prompt templates (`N = 30` prompts at `4,096` tokens, plus `N = 3` confirmation trials at `16,384` tokens).

Baseline `Olmicro-2.7B` retrieved the exact 6-digit PIN on **`30 / 30` trials at 4K**, **`3 / 3` at 1K / 8K / 16K**, and **`1 / 1` (`n=1`) at 32K**.

Then we tested three readout and layer ablations across the same 30 prompts at 4K and 3 prompts at 16K:

- **Erase all 24 GDN states right before the question (`wipe_all_24_gdn`):** Recall stayed **`30 / 30` at 4K** and **`3 / 3` at 16K**. *(Important caveat: GDN still ran normally during prompt prefill while the attention KV cache was constructed; this test shows that once prefill is done, readout does not depend on GDN holding the digits.)*
- **Blind the 6 Full-Attention layers past the last 64 tokens (`blind_attn_win64`), leaving all 24 GDN states untouched:** Recall dropped to **`0 / 30` at 4K** and **`0 / 3` at 16K** (`0 / 33` even for the first 3 digits).
- **Turn off one Full-Attention layer at a time (`L4, L9, L14, L19, L24, L29`):**
  - `L4`, `L9`, `L14`, and `L29` each scored **`30 / 30` (100%)** when zeroed individually.
  - `L24` scored **`28 / 30` (93.3%)** at 4K (two misses at 10% and 85% depth) and **`3 / 3`** at 16K.
  - Zeroing only **Attention Layer 19** (`1` of `30` layers) dropped exact recall to **`0 / 30` at 4K** (`19 / 30` emitted the first 3 digits like `770.` or `207.`, then stalled or drifted) and **`0 / 3` at 16K**.

![Where Exact Recall Lives at Readout](docs/charts/03_pin_memory_test.png)

![Baseline Recall Through 32K and All 6 Attention Layer Knockouts](docs/charts/04_all_attention_layers.png)

To measure how GDN scratchpads forget without extrapolating from a single short snippet, we dumped the learned decay gate `g` across all **384 GDN heads (`24 × 16`)** over **6 distinct `2,048`-token passages** (`12,288` tokens across systems prose, Python code, science prose, facility logs, math optimization, and technical dialogue) and computed **direct 1,000-token retention (`g^1000`)**:

- **`131 / 384` fast resetters (`< 10` tokens half-life):** Wipe continuously on local syntax and punctuation (`229 / 384 < 100` tokens).
- **Domain-adaptive median (`34.3` tokens):** Shorter on Python code (`20.4` tok) than on narrative science prose (`44.8` tok).
- **`59 / 384` long buffers (`>= 50%` retention at 1,000 tokens):** `10 / 384` exceed the full `2,048`-token half-life window, topped by `L3 · H8` (`98.9%` at `1K`, `97.9%` at `2K`), `L1 · H2` (`98.4%` at `1K`), and `L10 · H2` (`89.2%` at `1K`).

![How Much Signal Each GDN Scratchpad Keeps After 1,000 Tokens](docs/charts/05_gdn_memory_horizons.png)

---

## 2. Watching `Olmicro-275M` Wake Up Across 7 Training Checkpoints

AllenAI released **1,707 training checkpoints** without teacher distillation. We evaluated **7 snapshots** (`Step 0` to `622.5B` tokens) across `6` world-fact prompts, `6` arithmetic word problems, `6` Python completions (strict word-boundary scoring), `6` passkeys (`3` PINs at `2K` & `10K`), `3` validation passages for mean perplexity, and `3 × 1,024`-token GDN decay dumps:

- **By `Step 5k` (`13.1B` tokens):** Mean perplexity drops from `118,015` to `6.81`, `Code` reaches `5 / 6`, peak 1K GDN retention jumps to `93.9%` (`11 / 64` heads `>= 50%` at `1K`), and `10K` passkey hits **`3 / 3`** on a base checkpoint trained with `8K` windows (NoPE generalizes immediately).
- **Stage 2 mid-training (`522.5B` tokens) & Stage 3 (`622.5B` tokens):** Math word problems jump from **`1 / 6` (end of Stage 1) → `4 / 6` (Stage 2) → `6 / 6` (Stage 3)**, while Stage 3 pushes peak 1,000-token GDN retention from `92.2%` to **`97.9%`** (`7 / 64` heads retaining `>= 50%` at `1K`).

![Checkpoint Emergence Across Olmicro-275M](docs/charts/06_checkpoint_emergence.png)

---

## 3. How Retrieval Specialization Emerges Across Scale & Training

To test whether `Layer 19` is an accidental quirk or a general training dynamic across Olmicro, we ran single-layer knockouts across **all 5 model sizes (`275M` → `2.7B`, `N = 15` at `4K`)** and across **8 checkpoints of `Olmicro-2.7B` (`S1 5k` → `S3 Final`, `N = 9` at `2K` plus `8K` stage boundaries)**:

- **Every scale `>= 450M` bottlenecks at `60%–70%` depth:** `450M` (`L9` @ `60%` = `0/15`), `810M` (`L9` @ `60%` = `0/15`), `1.4B` (`L14` @ `70%` = `0/15`), and `2.7B` (`L19` @ `63%` = `0/30`), while earlier and final attention layers survive `93.3%–100%`. (`275M`, with only 2 attention layers, needs both.)
- **On `2.7B`, specialization forms between `5k` and `20k` steps:** At `Step 5k`, exact recall requires `L4` (`0/9`), `L9` (`0/9`), `L19` (`0/9`), *and* intact GDN state (`0/9`). By `Step 20k` (`~3.3%` of Stage 1), `L4` and `L9` become `9/9` redundant and `Layer 19` locks in permanently through Stage 3 (`0/9` at `2K`, `0/3` at `8K`).
- **Stage 3 (`64K` ext) decouples GDN at readout, not attention:** Wiping all 24 GDN states right before the question goes **`0/9` (`S1 5k`) → `3/9` (`S1 Final`) → `7/9` (`S2 Final`) → `9/9` (`S3 Final`)**.

Full cross-scale and checkpoint tables: [`docs/RETRIEVAL_EMERGENCE.md`](docs/RETRIEVAL_EMERGENCE.md).

![Cross-Scale Single-Layer Bottleneck](docs/charts/07_cross_scale_bottleneck.png)

![Training Emergence Trajectory Across 2.7B and 275M](docs/charts/08_layer19_emergence_trajectory.png)

---

## 4. Running It Without ROCm — And Breaking `126 tok/s`

On our first Vulkan run, `olmicro-275m-base` hit **`107.4 tok/s`** even though `VkQueryPool` GPU timestamps measured **`1.52 ms`** (`656 tok/s`) on the card. Over **83% of wall time (`7.78 ms`)** was spent on the CPU reading `401 KB` of logits over uncached PCIe BAR memory just to run `argmax`.

Moving `argmax` into a 2-pass GPU shader (reading back **4 bytes** instead of `401 KB`), fusing norms/residuals, and adding wave32 `subgroupClusteredAdd` matmuls brought `275M` to **`596.1 tok/s` (`5.55×`)**, matching CPU PyTorch `32 / 32` greedy tokens (`max_abs_diff = 0.00001`).

For `Olmicro-2.7B`, every BF16 decode step streams `5.07 GB` of weights, setting a `640 GB/s ÷ 5.07 GB = 126 tok/s` hardware bandwidth ceiling. Standalone `2.7B` achieves **`91.0 tok/s` (`462.8 GB/s` effective bandwidth)**. Using **`275M` (`596 tok/s`) as a speculative drafter**—with `2.7B` verifying `K + 1` tokens inside 16 KiB LDS shared memory (`write_state = 0`) before committing only accepted prefixes (`write_state = 1`)—pushes `2.7B` past its dense limit to **`187.6 tok/s` on code (`128 / 128` lossless greedy match)**.

![Decode Throughput and Speculative Decoding](docs/charts/01_vulkan_speedup.png)

![Where 10.95 ms per Token Goes](docs/charts/02_gpu_time_breakdown.png)

---

## Quick Start

### 1. Build Engine & Compile Shaders

Requires a Vulkan 1.3 driver (tested on Mesa `RADV GFX1201`), `g++` (C++17), `glslc`, and Vulkan loader (`libvulkan`):

```bash
make
```

### 2. Download Weights & Verify Exact Parity

```bash
python3 scripts/download_model.py --model allenai/olmicro-275m-base
python3 scripts/download_model.py --model allenai/olmicro-2.7b-base

python3 scripts/verify_parity.py
python3 scripts/verify_2_7b.py
python3 scripts/verify_spec.py
```

### 3. Run Inference Server or Reproduce Robustness Sweeps

```bash
# Speculative HTTP/stdio server
python3 scripts/server.py \
  --model-dir models/olmicro-2.7b-base \
  --draft-dir models/olmicro-275m-base \
  --spec-k 4
```

- [`docs/RETRIEVAL_EMERGENCE.md`](docs/RETRIEVAL_EMERGENCE.md) — Cross-scale (`275M`–`2.7B`) & 8-checkpoint `2.7B` retrieval specialization writeup
- [How Olmicro finishes a number it read earlier](docs/PHASE_RECALL.md) — Timed layer-19 interventions, source-token exchanges, held-out PINs, and independent CPU/Vulkan comparisons.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Engine layout, 22 compute shaders, 16 KiB LDS speculative verify, and CLI/stdio ablation schema
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) — Exact commands to reproduce the `N=30` / `16K` ablations, `6 × 2K` GDN retention sweep, checkpoint evaluation, and charts
- [`docs/SOCIAL_THREAD.md`](docs/SOCIAL_THREAD.md) — Direct, technical post & thread matched to `docs/charts/00`–`08`

## License

MIT — see [`LICENSE`](LICENSE).
