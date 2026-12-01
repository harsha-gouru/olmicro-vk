# How Retrieval Specialization Emerges Across Scale and Training in Olmicro

In `Olmicro-2.7B`, exact 6-digit PIN recall (`N = 30` at `4K`, `N = 3` at `16K`) collapses from `100%` to `0%` when **Attention Layer 19** (`1` of `30` layers, at `63.3%` depth) is zeroed, while the other `5` Full-Attention layers survive `93.3%–100%`.

Using AllenAI's published checkpoints and all 5 model sizes (`275M` to `2.7B`) on `olmicro_vk`, we investigated **how** this bottleneck forms.

---

## Summary Answers to the Four Research Questions

1. **When does `Layer 19` become the dominant retrieval layer?**
   **Very early in pretraining — between `Step 5,000` (`~0.8%` of Stage 1) and `Step 20,000` (`~3.3%` of Stage 1).** From `S1 20k` all the way through `S3 Final`, `Layer 19` stays `0 / 9` at `2K` (`0 / 3` at `8K` across Stage 1, 2, and 3 finals), while `L4, L9, L14, L29` remain `9 / 9` (`L24` is `8/9–9/9`).

2. **Does retrieval initially distribute across multiple layers before specializing?**
   **Yes.** At `Olmicro-2.7B` `Step 5,000`, baseline recall is already `9 / 9` at `2K`, but **three** attention layers are jointly required: zeroing **`L4` (`0 / 9`)**, **`L9` (`0 / 9`)**, or **`L19` (`0 / 9`)** breaks recall completely—along with wiping GDN states at readout (`0 / 9`). By `Step 20,000`, `L4` and `L9` shed that dependency (`9 / 9` each) and the circuit consolidates onto `Layer 19`.
   Interestingly, `Olmicro-275M` (`2` attention layers: `[L4, L9]`) moves in the **opposite** direction: early Stage 1 (`5k–60k`) relies solely on `L4` (`L4 = 0/15`, `L9 = 15/15`), and `L9` is only recruited in late Stage 1 / Stage 2 (`L9: 15/15 → 5/15 → 0/15`).

3. **Does long-context extension (`Stage 3`) cause `Layer 19` specialization?**
   **No.** Attention specialization onto `Layer 19` happens back in early Stage 1 (`8K` pretraining), long before Stage 2 mid-training or Stage 3 `64K` extension. At `8K` context, `S1 Final` (`0 / 3`), `S2 Final` (`0 / 3`), and `S3 Final` (`0 / 3`) behave identically when `L19` is zeroed.
   **What Stage 1 → Stage 3 *does* change is GDN readout coupling:** wiping all 24 GDN states right before the question breaks recall **`0 / 9` at `S1 5k` → `3 / 9` at `S1 Final` → `7 / 9` at `S2 Final` → `9 / 9` at `S3 Final`** (also `30 / 30` at `4K` and `3 / 3` at `16K`). Long-context training decouples final readout from GDN scratchpads rather than picking which attention layer retrieves.

4. **Does the same bottleneck emerge across smaller Olmicro models?**
   **Yes, for every scale with `>= 3` Full-Attention layers (`450M, 810M, 1.4B, 2.7B`).** In every single one, exact PIN recall (`N = 15` at `4K` for `275M–1.4B`, `N = 30` for `2.7B`) collapses to `0%` when zeroing **one penultimate-zone attention layer at `60%–70%` depth**, while earlier and final attention layers survive `93.3%–100%`.

---

## 1. Cross-Scale Bottleneck Across All 5 Models (`4K` Context)

![Single-Layer Bottleneck Around 60-70% Depth Across Scales](charts/07_cross_scale_bottleneck.png)

| Scale | Layers | Full-Attention Indices (Rel. Depth) | `Baseline` | `Wipe GDN @ Readout` | `Blind Attn (>64)` | Bottleneck Layer (`0%` Exact Hits) | Other Attention Layers (Zeroed Individually) |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **`275M`** (`N=15`) | 10 | `L4 (40%)`, `L9 (90%)` | `15/15` | `15/15` | `0/15` | Both (`L4 = 0/15`, `L9 = 0/15`) | — |
| **`450M`** (`N=15`) | 15 | `L4 (27%)`, `L9 (60%)`, `L14 (93%)` | `15/15` | `15/15` | `0/15` | **`L9` (`60%`, `0/15`)** | `L4 = 14/15`, `L14 = 15/15` |
| **`810M`** (`N=15`) | 15 | `L4 (27%)`, `L9 (60%)`, `L14 (93%)` | `15/15` | `15/15` | `0/15` | **`L9` (`60%`, `0/15`)** | `L4 = 15/15`, `L14 = 15/15` |
| **`1.4B`** (`N=15`) | 20 | `L4 (20%)`, `L9 (45%)`, `L14 (70%)`, `L19 (95%)` | `15/15` | **`2/15`** | `0/15` | **`L14` (`70%`, `0/15`)** | `L4, L9, L19 = 15/15` each |
| **`2.7B`** (`N=30`) | 30 | `L4, L9, L14, L19, L24, L29` | `30/30` | `30/30` | `0/30` | **`L19` (`63%`, `0/30`)** | `L4, L9, L14, L29 = 30/30`; `L24 = 28/30` |

*Note on `1.4B`:* Unlike `275M`, `450M`, `810M`, and `2.7B`, `Olmicro-1.4B` retains strong readout dependence on its GDN scratchpads (`wipe_all_gdn = 2/15` at `4K`), even though its attention bottleneck (`L14` at `70%` depth) is just as sharp (`0/15`).

---

## 2. Training Emergence Trajectory (`2.7B` & `275M`)

![Training Emergence Trajectory](charts/08_layer19_emergence_trajectory.png)

### `Olmicro-2.7B` Across 8 Checkpoints (`2K`, `N=9` + `8K`, `N=3`)

| Checkpoint | Stage / Step | `Base` | `L4` | `L9` | `L14` | `L19` | `L24` | `L29` | `Wipe GDN @ Readout` | `8K` (`L19` / `L24`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage1-step0005000` | S1 `5k` | `9/9` | **`0/9`** | **`0/9`** | `9/9` | **`0/9`** | `9/9` | `9/9` | **`0/9`** | — |
| `stage1-step0020000` | S1 `20k` | `9/9` | `9/9` | `9/9` | `9/9` | **`0/9`** | `9/9` | `9/9` | — | — |
| `stage1-step0100000` | S1 `100k` | `9/9` | `9/9` | `9/9` | `9/9` | **`0/9`** | `9/9` | `9/9` | — | — |
| `stage1-step0300000` | S1 `300k` | `9/9` | `9/9` | `9/9` | `9/9` | **`0/9`** | `8/9` | `9/9` | — | — |
| `stage1-step0604266` | S1 Final | `9/9` | `9/9` | `9/9` | `9/9` | **`0/9`** | `9/9` | `9/9` | **`3/9`** | **`0/3`** / `2/3` |
| `stage2-step0011921` | S2 Final | `9/9` | `9/9` | `9/9` | `9/9` | **`0/9`** | `9/9` | `9/9` | **`7/9`** | **`0/3`** / `3/3` |
| `stage3-step0012000` | S3 Mid | `9/9` | `9/9` | `9/9` | `9/9` | **`0/9`** | `8/9` | `9/9` | — | — |
| `stage3-step0023842` | S3 Final | `9/9` | `9/9` | `9/9` | `9/9` | **`0/9`** | `9/9` | `9/9` | **`9/9`** | **`0/3`** / `3/3` |

*Reproduce:* `python3 scripts/exp_cross_scale.py` and `python3 scripts/exp_layer19_trajectory.py` (raw outputs stored in [`data/results_cross_scale.json`](../data/results_cross_scale.json) and [`data/results_trajectory_2_7b.json`](../data/results_trajectory_2_7b.json)).
