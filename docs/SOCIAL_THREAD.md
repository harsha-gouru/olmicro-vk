# Social Thread & Short Post Drafts

Matching charts live in `docs/charts/01`–`06`.

---

## Short Post (X / Blog Intro)

Most small open LLMs only give you the final weights. AllenAI's **Olmicro** gives you 1,707 checkpoints, zero teacher distillation, and a 4:1 hybrid of Gated DeltaNet scratchpads + NoPE Full Attention.

I wrote a zero-ROCm C++/Vulkan engine from scratch on an AMD R9700 (`22` GLSL shaders, `596 tok/s` on `275M`, `187.6 tok/s` lossless speculative `2.7B`), then used it to poke inside the model's memory:

I hid a random made-up 6-digit PIN (`739418`) deep inside huge prompts up to `32K` tokens to see whether the model could genuinely look it back up. Recall was 100%.

Then we switched parts of its brain off right before the question:
- Wipe ALL 24 GDN scratchpads -> still retrieves `739418`!
- Blind the 6 Full-Attention layers past 64 tokens -> 100% fails
- Knock out ONLY Attention Layer 19 (1 of 30 layers) -> halts halfway (`"739."`)

`24 GDN` layers carry text flow and topic context (with a tiny minority stretching up to `67k`-token half-lives), while `Full Attention`—especially `Layer 19`—acts as the exact-lookup hub.

---

## 6-Tweet Thread Mapped to Charts `01`–`06`

1/ AllenAI's **Olmicro** (275M–2.7B) is a rare open lab specimen: 1,707 checkpoints, no teacher distillation, and a 4:1 hybrid of Gated DeltaNet scratchpads + NoPE Full Attention.

Built a zero-ROCm Vulkan engine (`olmicro_vk`) on an AMD R9700 to dissect how it learns and remembers. Thread 👇

2/ To test where exact memory lives, I hid a random made-up 6-digit PIN (`739418`) deep inside huge prompts (`1K–32K`).

Normal run: 5/5 pass. Wipe all 24 GDN scratchpads: still gets `739418`! Blind Attention (>64 tok): 100% fails.

[Attach `docs/charts/03_pin_memory_test.png`]

3/ Even crazier—we turned off each of the 6 Full-Attention layers one by one (`L4, L9, L14, L19, L24, L29`).

Five of them survive individually with every digit intact. Turning off ONLY **Layer 19** cuts the PIN in half: `"739."`.

[Attach `docs/charts/04_all_attention_layers.png`]

4/ Dumping the learned forget gates across all 384 GDN scratchpad heads (`24 × 16`) shows clear division of labor:
- `167/384` wipe in `<10` tokens (punctuation/syntax)
- Median head holds `15.5` tokens (phrases/code lines)
- Sparse anchors hold up to `67,108` tokens (`L3 · H8`)

[Attach `docs/charts/05_gdn_memory_horizons.png`]

5/ Watching `Olmicro-275M` wake up across 7 checkpoints (`Step 0` -> `622.5B` tokens):
- `5k` steps (`13B` tok): NoPE already solves `10K` passkey on an `8K`-trained model
- Stage 2 mid-training: arithmetic clicks (`150 miles` exact)
- Stage 3 (`64K` ext): max GDN half-life jumps `8.2×` (`4,133 -> 34,076` tok)

[Attach `docs/charts/06_checkpoint_emergence.png`]

6/ Under the hood, fixing an `83%` uncached PCIe logit-readback stall with a 4-byte GPU argmax jumped `275M` from `107 -> 596 tok/s`, and verifying `2.7B` inside 16 KiB LDS shared memory hit `187.6 tok/s` (`128/128` lossless speculative parity).

Repo + code + scripts + raw JSONs: https://github.com/harsha-gouru/olmicro-vk

[Attach `docs/charts/01_vulkan_speedup.png` and `docs/charts/02_gpu_time_breakdown.png`]
