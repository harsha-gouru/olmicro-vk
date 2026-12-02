# How Olmicro finishes a number it read earlier

December 1, 2026 · Olmicro-2.7B final checkpoint · AMD Radeon AI PRO R9700 and independent CPU PyTorch reference

[measured] **Olmicro could begin the correct number on every 4K trial after layer 19's attention output was muted at answer time. It finished none of them.** Allowing the layer's attention output while answering restored all 30 full PINs even when that output had been suppressed during the passage. The layer's cached values also carried information specific to the answer. Exchanging two records' suffix values often redirected the response to the other record's ending. [Phase outputs](../data/phase_recall/original.jsonl) · [Cache interventions](../data/phase_recall/cache_swap.jsonl)

## At what moment does layer 19 matter?

[measured] In one archived trial, the passage contained **770487**. The tokenizer reads the answer as a space, then the token **770**, then the token **487**. With the model intact, it produced the whole number. With layer 19's attention contribution muted from the last question token onward, the answer began **770.** Supplying the opening **770** ourselves still led to a period when we muted the layer as it processed that supplied token. This gives the model the correct history and tests its very next decision. [Raw first trial](../data/phase_recall/original.jsonl)

| Intervention | Single record, 4,096 tokens | Two labeled records, 2,048 tokens |
|---|---:|---:|
| Intact, generate the full PIN | 30/30 | 12/12 |
| Mute attention output during passage only, restore at question | 30/30 | 12/12 |
| Mute starting at the question, generate the full PIN | 0/30 | 0/12 |
| Mute starting at the last question token, generate the full PIN | 0/30 | 0/12 |
| Supply first three digits, model intact | 30/30 | 12/12 |
| Supply first three digits, mute starting when processing their token | 0/30 | 0/12 |

[measured] The table counts complete leading digit runs, scoring only the remaining digits when the prefix was supplied. The single-record set has ten PINs at three depths. The two-record set has six new passages, with both label queries asked on each. In the **last-question-token** condition, the model started with the correct three digits **30/30** and **12/12** times, respectively. Both sets then failed every complete PIN. Muting from the *start* of the question retained the right prefix in **26/30** and **11/12**. The timing of the intervention affects how much of the number survives. [Single-record outputs](../data/phase_recall/original.jsonl) · [Two-record outputs](../data/phase_recall/paired.jsonl)

![Timing of layer 19's contribution to PIN recall](charts/09_phase_recall.png)

[measured] The new switch suppresses only the attention contribution added to the layer's residual stream. The layer still computes and writes keys and values. The earlier whole-run knockout skipped those writes and reads together. That earlier switch again gave **0/30** complete PINs with **19/30** correct openings. All **60/60** intact and legacy-knockout generated texts matched the archive. An unmuted control with the same batch split at question onset scored **30/30** and **12/12**. An additional uncached replay matched all input and generated token IDs for **22/22** conditions on the first PIN at two depths. [Engine implementation](../src/olmicro_vk.cpp) · [Archived study](../data/results_hybrid.json) · [Uncached replay](../data/phase_recall/reference_uncached.jsonl)

[inferred] The final checkpoint can build a usable record while layer 19's attention output is muted through passage reading, provided its cache writes still happen. When the model must emit the second number token, that layer's attention output makes a causal difference. This leaves open how earlier layers encoded the requested label and number.

## Two records with the same first three digits

[measured] One passage gave Vault-3 the PIN **602227** and Vault-8 the PIN **602542**. We asked for Vault-3 and supplied **602** ourselves. Either record could explain that prefix. The only way to pick the intended ending from the two records was to use the question or another correlated cue. The intact model predicted **227**. After exchanging just the stored values at the two suffix positions in layer 19, it predicted **542**. The text, the question, every other layer, and the two keys remained unchanged. [Individual outputs and logits](../data/phase_recall/cache_swap.jsonl)

[measured] On this example the model originally ranked **227** first. The value swap pushed it to rank **291** and put **542** first. Muting all of layer 19's attention output for that single prediction produced a different error. A period became the most likely next token and **227** fell to rank **19**. Corrupting the association made the model copy a specific wrong answer. Removing the attention contribution made it end the number. [Raw next-token results](../data/phase_recall/cache_swap.jsonl)

[measured] The comparison used eight distinct record pairs. For each pair we asked for both labels and moved the same two records between near and far positions within a 512-token prompt. The requested suffix was 23–41 positions before the prediction in the near version and 468–489 in the far version. All 32 intact predictions were correct. Muting layer 19 only while consuming the final supplied prefix token left **2/16** correct nearby and **1/16** at a distance. Muting layer 14 or 24 at precisely the same moment left **32/32** correct for each. [Shared-prefix generations](../data/phase_recall/shared_prefix.jsonl)

![Requested versus alternate suffix under matched cache swaps](charts/10_pin_cache_swap.png)

[measured] Exchanging layer 19's two suffix values made the model emit the other record's suffix **20/32** times, including **12/16** far and **8/16** near. The other 12 stayed correct. Exchanging values at the positions containing the identical *prefixes* preserved all 32 answers. Exchanging suffix values at layer 14 preserved all 32 answers and the same operation at layer 24 preserved 31. A preserved top prediction can still conceal a change in confidence. [Vulkan cache interventions](../data/phase_recall/cache_swap.jsonl)

[inferred] For a single attention step, a key determines how much weight a stored position receives, and its matching value contributes the content mixed into the output. Exchanging only the two values assigns each to the other's weight. Exchanging only the two keys gives the same weighted mixture algebraically. These are two implementations of the same perturbation. Exchanging each key **with** its value preserves the mixture up to floating-point summation order. That control preserved the top token in **32/32** cases. [Attention shader](../shaders/attn_decode.comp) · [Numerical controls](../data/phase_recall/cache_swap.jsonl)

## How concentrated is the effect inside layer 19?

[measured] Each of layer 19's eight key/value groups supplies two query heads. We exchanged the values in one group at a time and measured how far the requested suffix fell relative to the other record's suffix. We ranked groups by the median change in that score difference, with the selection rule fixed before these runs. Group **4** (zero-based) ranked first with a median drop of **6.78** logits and **5/32** answers switching to the other suffix. Group **6** ranked second by median drop (**4.83**), yet caused **13/32** switches. Each other group caused zero switches alone. A change in score depends on how much evidence moves. A change in the winning answer also depends on how close the two answers were initially. [All eight groups](../data/phase_recall/group_discovery.jsonl)

[measured] We froze the choice of group 4, then generated **eight fresh record pairs** with previously unseen prefixes and PINs. Across their 32 queries, intact inference got **32/32** correct. Exchanging group 4's values alone redirected **4/32** answers to the other record. Exchanging the other seven groups together redirected **12/32**. Exchanging all eight redirected **24/32**. Permuting the matching keys together with group 4's values kept **32/32** correct. [Held-out predictions](../data/phase_recall/group_confirmation.jsonl)

[measured] **The value swap was more likely to redirect an answer about the earlier record.** In a post-hoc breakdown, the swap redirected every query about the earlier record, **16/16** on discovery and **16/16** on the fresh pairs. For queries about the later record, it redirected **4/16** and **8/16**, respectively. The labels alternated positions across pairs. Relative order and the distance from each record to the question still vary together, so these data leave the reason for the asymmetry open. [Discovery records](../data/phase_recall/cache_swap.jsonl) · [Held-out records](../data/phase_recall/group_confirmation.jsonl)

[inferred] Several groups can carry information that affects the answer. Group 4 affects the relative scores even when the model still returns the correct suffix. The whole-layer result does not identify an individual query head, and the complement intervention does not isolate group 6 on held-out PINs. [Group-selection protocol](PHASE_RECALL_PROTOCOL.md)

## Independent reproduction

[measured] Ai2's Transformers implementation ran locally on the CPU in float32, loading the same released weights. It performed the cache exchanges on PyTorch tensors and muted the residual through a hook on the post-attention normalization output. The independent CPU and Vulkan implementations agreed on the top token for **320/320** decisions across the ten interventions on the 32 discovery prompts. They also agreed on **160/160** decisions across five interventions on the held-out prompts. The implementations used identical inputs. The second runtime checks the calculation. New record pairs provide the generalization check. [CPU results](../data/phase_recall/torch_reference.jsonl) · [Held-out Vulkan repeat](../data/phase_recall/group_vulkan.jsonl) · [Reference driver](../scripts/verify_phase_torch.py)

## Relation to other retrieval work

[official] Ai2 evaluates the intact models on long-context retrieval. Its RULER-10 includes eight needle-in-a-haystack tasks and two question-answering tasks. The internal interventions here ask what the model uses at the instant it emits a particular token. [Olmicro technical report, Appendix E](https://allenai.org/papers/olmicro#page=1)

[official] Wu and colleagues previously identified attention heads that copy tokens from context in other transformer families. They tested targeted head ablations against controls. These Olmicro experiments examine a narrower behavior using cache entries whose source token identities are known. [Retrieval Head Mechanistically Explains Long-Context Factuality](https://arxiv.org/abs/2404.15574)

## Where the evidence ends

[measured] All new experiments use the final 2.7B checkpoint, greedy decoding, synthetic records and a tokenizer that splits the tested PINs into two number tokens. Near/far placements and two label queries reuse each record pair. The held-out PINs change the numbers while keeping the prompt design. The independent PyTorch checks cover the 512-token mechanism experiments. The 4K phase sweep uses the Vulkan engine and archived outputs as its reference. [Protocol and reproduction commands](PHASE_RECALL_PROTOCOL.md)

[inferred] The interventions identify a causal contribution to the second number token under these conditions. The process that maps a label to a particular record may span earlier layers, and artificial key/value swaps can create internal states that ordinary inputs rarely produce. Testing names or nonnumeric strings with the same token lengths would show whether this is a broader copying mechanism. [Complete result summary](../data/phase_recall/summary.json)
