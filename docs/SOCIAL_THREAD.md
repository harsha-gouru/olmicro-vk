# Post & Thread Drafts

Direct, concrete summaries matched to `docs/charts/00`–`08`.

---

## Research Follow-Up Post (Attach `docs/charts/07_cross_scale_bottleneck.png` and `docs/charts/08_layer19_emergence_trajectory.png`)

On @allen_ai's Olmicro `4:1` hybrids, why does exact retrieval bottleneck on a single full-attention layer (`Layer 19` in 2.7B)?

I swept all 5 model sizes (`275M → 2.7B`, `N=15–30`) and 8 checkpoints of `2.7B` (`S1 5k → S3 Final`) on an AMD R9700:

- **Every scale >= 450M concentrates verbatim recall at 60–70% depth:** `450M` (`L9`, 60% = `0/15`), `810M` (`L9`, 60% = `0/15`), `1.4B` (`L14`, 70% = `0/15`), `2.7B` (`L19`, 63% = `0/30`), while earlier & final attention layers survive `93–100%`.
- **On 2.7B, it starts distributed at step 5k** (`L4=0/9`, `L9=0/9`, `L19=0/9`, `wipeGDN=0/9`) and collapses onto **Layer 19 by step 20k** — long before Stage 2 or 64K extension (`S1/S2/S3` are all `0/3` at 8K).
- **Stage 1 → Stage 3 decouples GDN readout:** Wiping all 24 GDN states right before the question goes `0/9` (`S1 5k`) → `3/9` (`S1 Final`) → `7/9` (`S2 Final`) → `9/9` (`S3 Final`).

All data, Vulkan shaders, & scripts: https://github.com/harsha-gouru/olmicro-vk

---

## Single Post (Attach `docs/charts/00_x_hero_4to1.png`)

Everyone is highlighting @allen_ai's Olmicro `4:1` hybrid pattern (4 Gated DeltaNet layers + 1 full-attention layer, repeated).

I wrote a zero-ROCm C++/Vulkan engine for it on an AMD R9700 and ran layer knockouts across 33 buried-PIN trials (30 at 4K + 3 at 16K):

- Wipe all 24 GDN states right before the question (KV cache built with GDN): 33/33 pass
- Blind the 6 full-attention layers (>64 tok) at readout (GDN intact): 0/33 pass
- Turn off 1 attention layer at a time: L4/L9/L14/L29 stay 30/30, L24 is 28/30 (3/3 at 16K)
- Turn off only Layer 19: 0/30 at 4K, 0/3 at 16K

On the same engine, using 275M (596 tok/s) to speculatively draft for 2.7B hits 187.6 tok/s with 128/128 exact match.

22 Vulkan shaders, raw JSONs & scripts: https://github.com/harsha-gouru/olmicro-vk

---

## 6-Post Sequence Mapped to Charts `01`–`06`

1/ Where does exact recall sit inside a hybrid RNN-attention model?

On AllenAI's **Olmicro-2.7B** (`24` GDN scratchpad layers + `6` NoPE Full-Attention layers), zeroing a single layer—**Attention Layer 19**—drops 6-digit PIN recall from **`30/30` (100%) to `0/30` (0%)** at 4K (`0/3` at 16K). Every other attention layer survives `28/30` to `30/30` individually.

Here is how the rest of the model behaves across 33 retrieval trials, 6 domains, and 7 checkpoints:

2/ **Readout ablation across 30 prompts at 4K (`10` PINs × `10%/50%/85%` depth × `3` corpora) + 3 at 16K:**

- Wipe all 24 GDN states right before the question (after prefill populated the KV cache): **`30/30` (4K) and `3/3` (16K)**—readout stays 100% intact without GDN state.
- Blind Attention past the last 64 tokens at readout (GDN states intact): **`0/30` (4K) and `0/3` (16K)**.

[Attach `docs/charts/03_pin_memory_test.png`]

3/ **Single-layer knockouts across all 6 Full-Attention layers (`4, 9, 14, 19, 24, 29`):**

- `L4, L9, L14, L29` zeroed individually: `30/30` each at 4K
- `L24` zeroed: `28/30` (93.3% at 4K, `3/3` at 16K)
- **`L19` zeroed: `0/30` at 4K, `0/3` at 16K** (`19/30` trials emit the first 3 digits like `770.` or `334.` before stalling)

[Attach `docs/charts/04_all_attention_layers.png`]

4/ **Inside all 384 GDN scratchpad heads (`6 × 2,048`-token passages across code, logs, prose, math, science, dialogue):**

Measuring direct `1,000`-token retention (`g^1000`):
- `131/384` heads reset in `<10` tokens (syntax/punctuation)
- Median half-life is domain-dependent: `20.4` tokens on Python vs `44.8` tokens on science prose (`34.3` overall)
- `59/384` keep `>=50%` signal at `1,000` tokens (`10/384` exceed a `2,048`-token half-life), led by `L3·H8` (`98.9%` at 1K, `97.9%` at 2K)

[Attach `docs/charts/05_gdn_memory_horizons.png`]

5/ **Evaluating 7 `Olmicro-275M` checkpoints (`0B` → `622.5B` tokens) across 18 skill prompts + 6 passkeys + 3×1K decay runs:**

- At `Step 5k` (`13.1B` tok), NoPE already gets `3/3` on `10K` passkey even though Stage 1 trains on `8K` windows.
- Math word problems jump in Stage 2 (`1/6 → 4/6 → 6/6`).
- Peak `1,000`-token GDN retention reaches `97.9%` in Stage 3 (`7/64` heads `>=50%` at `1K`).

[Attach `docs/charts/06_checkpoint_emergence.png`]

6/ **Engine notes (`olmicro_vk`, zero PyTorch/ROCm on AMD R9700 RADV):**

- Replacing `401 KB` uncached PCIe BAR logit readbacks with a 4-byte GPU `argmax` shader jumped `275M` from `107.4 → 596.1 tok/s` (`32/32` parity).
- Speculative `2.7B + 275M` verification runs candidate GDN steps in 16 KiB LDS shared memory (`write_state=0`) and commits only accepted prefixes, reaching **`187.6 tok/s`** on code (`128/128` lossless greedy match).

Repo + code + raw JSONs: https://github.com/harsha-gouru/olmicro-vk

[Attach `docs/charts/01_vulkan_speedup.png` and `docs/charts/02_gpu_time_breakdown.png`]
