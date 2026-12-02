# Olmicro PIN recall experiment design

[measured] The reference implementation is the local checkout at `1d2ab87d514cf64884e7ca20e243147f10deb5d9`. The run uses the final Olmicro-2.7B checkpoint on an AMD Radeon AI PRO R9700. The installed weights, tokenizer and config matched the model's local checksum manifest. For the archived example, the installed tokenizer encodes a leading space as token 220, `770` as 20772 and `487` as 22184.

[assumed] The question is whether the contribution from attention in layer 19 is needed when reading a passage, when answering the question, or specifically when selecting the next token after a correct first number token. Each prompt receives each intervention. Greedy predictions and token IDs are retained. Timing is incidental.

## Primary trials

[assumed] Reuse all ten archived six-digit PINs at their three depths. Compare intact inference and the old full-run attention knockout with the archived text, then mute only the attention contribution entering the residual stream. Keep the layer's key and value writes, the feed-forward network and the remainder of the model active. Place the mute over passage positions only, from the question onwards, or from the last question token onwards. Include a control with the question-boundary batch split and no layer muted.

[assumed] Supply the correct opening three digits to eliminate errors inherited from the first generated number token. Compare the intact continuation with muting throughout, during the question and answer, from the last question token, or starting only when processing the supplied prefix's last token. In a causal language model that last input token predicts the first token of the remaining suffix. Count a full six-digit or remaining three-digit answer only if it is the complete leading digit run. Keep archive text agreement separate from this stricter scoring rule.

[assumed] Repeat the phase comparison on six new passages containing two labeled PINs, asking for each label on the identical passage. Record both target and decoy hits and the intact success rate for each record position. Interpret effects separately for cases where intact inference succeeds. Report denominators for both prompts and passages.

## Mechanism controls

[assumed] Use eight new pairs with a common three-digit prefix and distinct one-token suffixes. Query both labels with the prefix already supplied. Move the same record block from the beginning to the end of otherwise identical filler. Compare the first suffix-token decision with single-position attention muting at layers 14, 19 and 24, an intact control, and a sham. Sharing the prefix prevents it from uniquely identifying the record. The near condition still includes the question and intervening record text.

[assumed] As a follow-up diagnostic, exchange the cached vectors at the two recorded suffix positions immediately before predicting the remaining token. At layer 19 test exchanging only keys, only values, or both. Exchanging both keeps the set of key/value pairs intact and is a numerical control. Compare correct/foil token scores with intact inference and control positions or layers. A difference establishes sensitivity to this manipulation in this engineered task. It does not locate the entire memory circuit.

[measured] This design was recorded during the first original-prompt replication. Its normal and legacy outputs and several phase results for that first PIN had already appeared. The distinct-prefix corpus, shared-prefix controls and cache-exchange study had produced no inspected outcomes at the time their respective designs were chosen.

## Reproduction

[measured] These runs used Python 3.12.15, GCC 16.2.1, RADV GFX1201, and local weights with SHA-256 `fea6c5fff8fa33771978cdc47eab87f0e2b8f28c284734dde29f5dbdb65ad64a`. The tokenizer SHA-256 was `18e309ad7f9c60037eaf26aca401a96128187cad2bdfa01a508dca7526bf6300`. On Omarchy the isolated run directory is `~/Projects/olmicro-vk/experiments/phase-recall-20261201`. It reuses the project's installed shaders, tokenizer environment and model.

[measured] The experiment drivers use the stdio interface and log each completed trial/condition pair to JSONL. The following reference commands run from the repository root with a built Vulkan model runner, `tokenizers`, the local model directory, and Ai2's installed CPU reference.

```sh
make
python scripts/exp_phase_recall.py --study original --output data/phase_recall/original.jsonl
python scripts/exp_phase_recall.py --study paired --output data/phase_recall/paired.jsonl
python scripts/exp_shared_prefix.py --output data/phase_recall/shared_prefix.jsonl
g++ -O3 -std=c++17 -Isrc scripts/probe_pin_cache.cpp -lvulkan -lpthread -o probe_pin_cache
python scripts/exp_pin_cache.py --shared-results data/phase_recall/shared_prefix.jsonl --output data/phase_recall/cache_swap.jsonl
HF_HUB_OFFLINE=1 python scripts/verify_phase_torch.py --output data/phase_recall/torch_reference.jsonl
```

[measured] An optional cached build speeds repeated 4K queries by retaining complete GPU snapshots after identical leading token sequences and identical early interventions. The core experiment also runs without this optimization. To reproduce the cached build used for the 30-prompt phase study, use the following commands with a fresh output path.

```sh
patch -s -o src/olmicro_vk_cached.cpp src/olmicro_vk.cpp scripts/phase_prefix_cache.patch
g++ -O3 -std=c++17 -Isrc src/olmicro_vk_cached.cpp -lvulkan -lpthread -o olmicro_vk_cached
OLMICRO_PHASE_CACHE=1 python scripts/exp_phase_recall.py --binary ./olmicro_vk_cached --study original --output data/phase_recall/original_cached.jsonl
```

## Group-level follow-up

[measured] The model config declares 16 query heads, eight key/value groups and 128 components per head. Two query heads share each key/value group. The idea for this follow-up came after inspecting preliminary whole-layer swaps and before inspecting any individual group results.

[assumed] On the shared-prefix discovery set, exchange just one group's two cached suffix value vectors at a time. Select the group with the largest median decrease in the requested-minus-foil logit among intact-correct queries. Break ties by smaller zero-based index. Freeze that choice before evaluating fresh record pairs generated from a separate seed. On those held-out numbers compare intact inference, exchanging just the selected group, exchanging all seven other groups together, exchanging all eight, and a matched key/value permutation in the selected group. Treat the eight record pairs as the underlying units because the two labels and two placements repeat each pair. This tests transfer to new numbers within the same prompt designs.

[measured] The per-group analysis uses Ai2's installed Transformers plugin at upstream revision `ee2ebcdb619899f7f6384730f091cb69c33b30e3`. The separate Vulkan probe exchanges the same channels directly in shader cache memory. The final two commands verify complete row coverage and draw the figures using the saved outputs.

```sh
HF_HUB_OFFLINE=1 python scripts/exp_pin_groups.py --discovery data/phase_recall/group_discovery.jsonl --confirmation data/phase_recall/group_confirmation.jsonl --threads 6
g++ -O3 -std=c++17 -Isrc scripts/probe_pin_group_vk.cpp -lvulkan -lpthread -o probe_pin_group_vk
python scripts/verify_pin_group_vk.py --confirmation data/phase_recall/group_confirmation.jsonl --output data/phase_recall/group_vulkan.jsonl
python scripts/summarize_phase_recall.py data/phase_recall
python scripts/plot_phase_recall.py
```
