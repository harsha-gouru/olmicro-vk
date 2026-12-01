# Post & Thread Drafts

Direct, concrete summaries matched to `docs/charts/01`–`06`.

---

## Single Post

Across 30 needle-in-a-haystack trials at 4K (`10` random PINs × `3` depths across 3 domains) and 3 trials at 16K on AllenAI's **Olmicro-2.7B**:

- Baseline recall: `30/30` at 4K, `3/3` at 16K, `1/1` at 32K
- Erase all 24 GDN states right before the question (KV cache already built with GDN during prefill): `30/30` at 4K, `3/3` at 16K
- Blind the 6 Full-Attention layers past 64 tokens at readout (GDN untouched): `0/30` at 4K, `0/3` at 16K
- Knock out ONE Full-Attention layer at a time:
  - `L4, L9, L14, L29`: `30/30` each
  - `L24`: `28/30` at 4K (`3/3` at 16K)
  - **`Layer 19` (`1` of `30` layers): `0/30` at 4K, `0/3` at 16K** (`19/30` output the first 3 digits, e.g. `770.`, then stall)

All tests ran on a custom zero-ROCm C++17 + Vulkan 1.3 engine (`22` GLSL shaders) on an AMD R9700 (`596.1 tok/s` on `275M`, `187.6 tok/s` on lossless `2.7B` speculative decoding).

Code, shader source, raw trial JSONs, and reproduction scripts: https://github.com/harsha-gouru/olmicro-vk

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
