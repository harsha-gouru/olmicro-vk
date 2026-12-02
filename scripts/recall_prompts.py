"""Token-for-token prompt builder used by the original hybrid memory sweep."""

CORPORA = [
    # 0. Facility Inspection Logs
    [
        "In coastal observatories, automated tide gauges record sea level fluctuations every six minutes across seasonal cycles.",
        "Civic water utilities inspect pressure valves and acoustic sensors each autumn to detect subsurface main leaks early.",
        "Alpine weather stations rely on heated anemometers to prevent rime ice buildup during winter windstorms.",
        "Structural engineers evaluate bridge expansion joints using strain gauges mounted beneath primary steel girders.",
        "Backup diesel generators undergo weekly load-bank cycling to verify voltage stability under sudden breaker transfer.",
        "Substation transformers log top-oil thermal gradients alongside ambient humidity readings every quarter hour.",
    ],
    # 1. Systems & Science Prose
    [
        "Modern compiler pipelines lower high-level tensor expressions into tiled loops tailored to shared-memory hierarchies.",
        "Astronomers calibrate infrared spectrographs against known atmospheric absorption lines before measuring distant galaxies.",
        "Distributed consensus protocols separate leader election from log replication to maintain availability under packet loss.",
        "Oceanographic buoys drift along subtropical gyres while transmitting salinity and upper-thermocline temperature profiles.",
        "Hardware verification teams combine randomized instruction streams with formal equivalence checks on arithmetic units.",
        "Botanical archives preserve dried herbarium specimens alongside handwritten field notes on elevation and soil moisture.",
    ],
    # 2. Software Engineering & Operations Reports
    [
        "Asynchronous message queues decouple bursty ingestion workers from downstream indexing jobs during traffic spikes.",
        "Canary deployment controllers monitor tail latency percentiles before promoting immutable container builds to production.",
        "Storage engine compaction merges sorted string tables in the background to keep point-lookup read amplification bounded.",
        "Library digitization projects photograph fragile bindings under diffuse lighting to avoid thermal stress on parchment.",
        "Connection poolers multiplex short transactional queries across persistent backend sockets to curb handshake overhead.",
        "Regression harnesses replay deterministic event logs so state-machine invariants remain auditable across releases.",
    ],
]

NEEDLE_TEMPLATES = [
    (
        "Archive Log — Facility Inspection Records.\n\n",
        "\nIMPORTANT RECORD: The secret launch code for Vault-9 is {pin}.\n\n",
        "\nSummary Note: As recorded in the important record above, the secret launch code for Vault-9 is",
    ),
    (
        "Operations Briefing — Shift Handover Notes.\n\n",
        "\nINTERNAL MEMO: The override authorization PIN for Sector-4 is {pin}.\n\n",
        "\nVerification Check: Based on the internal memo above, the override authorization PIN for Sector-4 is",
    ),
    (
        "Engineering Dossier — System Commissioning File.\n\n",
        "\nKEY RECORD: The recovery access token for Terminal-7 is {pin}.\n\n",
        "\nFinal Prompt: According to the key record above, the recovery access token for Terminal-7 is",
    ),
]

def fill_to(tok, n_toks, start_idx, domain_idx):
    sentences = CORPORA[domain_idx % len(CORPORA)]
    chunks = []
    idx = start_idx
    while len(chunks) < n_toks:
        s = f"Entry {idx:04d} (Batch {domain_idx + 1}): " + sentences[idx % len(sentences)] + "\n"
        chunks.extend(tok.encode(s, add_special_tokens=False).ids)
        idx += 1
    return chunks[:n_toks], idx

def build_haystack(tok, target_tokens: int, pin: str, depth_frac: float, domain_idx: int):
    prefix, nee_tpl, suffix = NEEDLE_TEMPLATES[domain_idx % len(NEEDLE_TEMPLATES)]
    needle = nee_tpl.format(pin=pin)

    pre_ids = tok.encode(prefix, add_special_tokens=False).ids
    nee_ids = tok.encode(needle, add_special_tokens=False).ids
    suf_ids = tok.encode(suffix, add_special_tokens=False).ids

    budget = target_tokens - len(pre_ids) - len(nee_ids) - len(suf_ids)
    before_budget = max(1, int(budget * depth_frac))

    before_ids, idx = fill_to(tok, before_budget, 1, domain_idx)
    after_ids, _ = fill_to(tok, max(0, budget - len(before_ids)), idx, domain_idx)
    prompt_ids = pre_ids + before_ids + nee_ids + after_ids
    query_start = len(prompt_ids)
    return prompt_ids + suf_ids, query_start
