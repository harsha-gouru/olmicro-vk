#!/usr/bin/env python3
"""Render 6 single-focus, minimal white-background 2x Retina PNG charts from verified multi-trial JSON."""

import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "docs" / "charts"
HTML_DIR = OUT_DIR / "_html"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HTML_DIR.mkdir(parents=True, exist_ok=True)

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

with open(DATA_DIR / "results_hybrid.json") as f:
    HYBRID = json.load(f)
with open(DATA_DIR / "results_checkpoints.json") as f:
    CKPTS = json.load(f)["checkpoints"]

BASE_CSS = """
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: #FFFFFF;
    color: #111827;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .canvas {
    padding: 40px 48px;
    background: #FFFFFF;
  }
  .header { margin-bottom: 24px; }
  .eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #6B7280;
    margin-bottom: 6px;
  }
  .title {
    font-size: 26px;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.2;
    color: #111827;
    margin: 0 0 6px 0;
  }
  .subtitle {
    font-size: 14.5px;
    line-height: 1.48;
    color: #4B5563;
    margin: 0;
  }
  .section-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #6B7280;
    margin-bottom: 10px;
  }
  .mono {
    font-family: "SF Mono", ui-monospace, Menlo, monospace;
  }
  .takeaway {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 13.5px;
    line-height: 1.48;
    color: #374151;
    margin-top: 20px;
  }
  .takeaway strong { color: #111827; font-weight: 700; }
  .badge {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.05em;
    padding: 3px 9px;
    border-radius: 999px;
    white-space: nowrap;
    display: inline-block;
  }
  .badge-pass { background: #ECFDF5; color: #059669; }
  .badge-warn { background: #FFFBEB; color: #B45309; }
  .badge-fail { background: #FEE2E2; color: #DC2626; }
"""


def render_png(name: str, html_body: str, width: int, height: int):
    html_path = HTML_DIR / f"{name}.html"
    png_path = OUT_DIR / f"{name}.png"
    html_path.write_text(html_body)
    subprocess.run(
        [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={width},{height}",
            f"--screenshot={png_path}",
            html_path.as_uri(),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"Rendered {png_path} ({width}x{height} @2x)")


def chart_01_vulkan_speedup():
    rows = [
        ("275M Baseline", "Uncached CPU readback", 107.4, "#CBD5E1", "107.4 tok/s", ""),
        ("275M Optimized", "19 fused shaders + GPU argmax", 596.1, "#475569", "596.1 tok/s", "5.55x faster"),
        ("2.7B Standalone", "Single-token BF16 decode", 91.0, "#94A3B8", "91.0 tok/s", "72.3% bus peak"),
        ("2.7B + 275M · K=4 Prose", "Speculative draft + verify", 115.7, "#3B82F6", "115.7 tok/s", "1.27x"),
        ("2.7B + 275M · K=4 Math", "Speculative draft + verify", 129.3, "#2563EB", "129.3 tok/s", "Breaks 126 ceiling"),
        ("2.7B + 275M · K=4 Code", "Speculative draft + verify", 163.2, "#1D4ED8", "163.2 tok/s", "1.79x"),
        ("2.7B + 275M · K=8 Code", "7.00/8 accepted per verify", 187.6, "#0F172A", "187.6 tok/s", "2.06x lossless"),
    ]
    max_v = 760.0
    roof_pct = (126.0 / max_v) * 100.0

    bars_html = []
    for i, (label, sub, val, col, txt, tag) in enumerate(rows):
        pct = (val / max_v) * 100.0
        sep = 'margin-top:12px; padding-top:12px; border-top:1px solid #F1F5F9;' if i == 2 else ""
        tag_html = f'<span class="tag">{tag}</span>' if tag else ""
        bars_html.append(f"""
        <div class="bar-row" style="{sep}">
          <div class="bar-meta">
            <div class="bar-name">{label}</div>
            <div class="bar-sub">{sub}</div>
          </div>
          <div class="bar-track">
            <div class="roofline" style="left:{roof_pct:.2f}%;"></div>
            <div class="bar-fill" style="width:{pct:.2f}%; background:{col};"></div>
            <span class="bar-val mono" style="left:calc({pct:.2f}% + 10px);">{txt} {tag_html}</span>
          </div>
        </div>""")

    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      {BASE_CSS}
      .canvas {{ width: 1280px; }}
      .chart-box {{
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 20px 24px 22px 24px;
        position: relative;
      }}
      .roof-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 14px;
      }}
      .roof-pill {{
        font-size: 12px;
        font-weight: 600;
        color: #B45309;
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        padding: 4px 10px;
        border-radius: 999px;
      }}
      .bar-row {{
        display: grid;
        grid-template-columns: 235px 1fr;
        gap: 18px;
        align-items: center;
        margin-bottom: 11px;
      }}
      .bar-row:last-child {{ margin-bottom: 0; }}
      .bar-name {{ font-size: 13.5px; font-weight: 650; color: #111827; }}
      .bar-sub {{ font-size: 11.5px; color: #6B7280; margin-top: 1px; }}
      .bar-track {{ position: relative; height: 28px; background: #F8FAFC; border-radius: 6px; }}
      .roofline {{ position: absolute; top: -6px; bottom: -6px; width: 0; border-left: 1.8px dashed #D97706; z-index: 2; }}
      .bar-fill {{ height: 100%; border-radius: 6px; position: relative; z-index: 1; }}
      .bar-val {{
        position: absolute; top: 50%; transform: translateY(-50%);
        font-size: 12.5px; font-weight: 700; color: #111827;
        background: #F8FAFC; padding: 2px 6px; border-radius: 5px;
        white-space: nowrap; z-index: 3;
      }}
      .tag {{
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", Arial, sans-serif;
        font-size: 11px; font-weight: 600; color: #1D4ED8;
        background: #EFF6FF; padding: 2px 7px; border-radius: 999px; margin-left: 6px;
      }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">OLMICRO_VK &middot; ZERO ROCM VULKAN ENGINE (AMD R9700 32 GB)</div>
        <h1 class="title">Decode Throughput &amp; Breaking the Dense 126 tok/s Ceiling</h1>
        <p class="subtitle">Custom C++17 + 22 GLSL compute shaders running BF16 directly on Mesa RADV, paired with lossless 275M-drafted speculative decoding.</p>
      </div>
      <div class="chart-box">
        <div class="roof-header">
          <div class="section-label" style="margin:0;">Measured Decode Speed (Tokens / Second)</div>
          <div class="roof-pill">Dashed line: 126 tok/s dense BF16 memory-bus limit for 2.7B (640 GB/s &divide; 5.07 GB)</div>
        </div>
        {"".join(bars_html)}
      </div>
      <div class="takeaway">
        <strong>Why speculative decoding breaks the ceiling:</strong> Reading 5.07 GB of 2.7B weights once per verify batch instead of once per token lets 2.7B check up to 9 tokens in one pass—hitting <strong>187.6 tok/s</strong> on code with <strong>128/128 lossless token parity</strong>.
      </div>
    </div></body></html>"""
    render_png("01_vulkan_speedup", html, 1280, 628)


def chart_02_gpu_breakdown():
    parts = [
        ("MLP Layers (SwiGLU + Down)", 53.3, "#0F172A", "Large 3-matrix dense projections dominate memory bandwidth"),
        ("GDN State Step (24 Layers)", 15.9, "#0D9488", "Recurrent 16x168x128 scratchpad update across 24 GDN layers"),
        ("GDN Projections (Q/K/V/Z/A/B)", 13.5, "#2563EB", "Linear input & gate projections before conv/step"),
        ("GDN Output Proj + Gated Norm", 5.7, "#60A5FA", "Per-head RMSNormGated + O_proj writeback"),
        ("LM Head + GPU Argmax", 4.5, "#64748B", "49,152-vocab projection + 2-pass GPU argmax (4-byte readback)"),
        ("Full Attention (6 Layers)", 3.9, "#D97706", "NoPE QKV projections, KV cache lookup & output"),
        ("Peri-Norms + Residual Add", 2.2, "#CBD5E1", "Fused post-norm + residual accumulate kernels"),
    ]
    strip_segs = "".join(
        f'<div style="width:{pct}%; background:{col}; height:100%;"></div>'
        for _, pct, col, _ in parts
    )
    rows_html = []
    for name, pct, col, desc in parts:
        w = (pct / 60.0) * 100.0
        rows_html.append(f"""
        <div class="row">
          <div>
            <div class="r-name"><span class="dot" style="background:{col};"></span>{name}</div>
            <div class="r-desc">{desc}</div>
          </div>
          <div class="r-track"><div class="r-fill" style="width:{w:.2f}%; background:{col};"></div></div>
          <div class="r-pct mono">{pct:.1f}%</div>
        </div>""")

    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      {BASE_CSS}
      .canvas {{ width: 1280px; }}
      .card {{ border: 1px solid #E5E7EB; border-radius: 12px; padding: 20px 24px; }}
      .strip {{ display: flex; height: 16px; border-radius: 8px; overflow: hidden; gap: 2px; margin-bottom: 20px; background: #F1F5F9; }}
      .row {{ display: grid; grid-template-columns: 380px 1fr 74px; gap: 18px; align-items: center; padding: 9px 0; border-bottom: 1px solid #F1F5F9; }}
      .row:last-child {{ border-bottom: none; padding-bottom: 0; }}
      .r-name {{ font-size: 13.5px; font-weight: 650; color: #111827; display:flex; align-items:center; gap:8px; }}
      .dot {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; flex-shrink:0; }}
      .r-desc {{ font-size: 11.8px; color: #6B7280; margin-left: 18px; margin-top: 2px; }}
      .r-track {{ height: 16px; background: #F8FAFC; border-radius: 5px; overflow: hidden; }}
      .r-fill {{ height: 100%; border-radius: 5px; }}
      .r-pct {{ font-size: 14px; font-weight: 700; color: #111827; text-align: right; }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">VULKAN GPU PROFILER &middot; OLMICRO-2.7B SINGLE-TOKEN DECODE</div>
        <h1 class="title">Where Every 10.95 ms / Token Step Spends Its GPU Time</h1>
        <p class="subtitle">Measured with Vulkan VkQueryPool hardware timestamps (<strong>462.8 GB/s</strong> effective memory bandwidth = 72.3% of the R9700 hardware bus).</p>
      </div>
      <div class="card">
        <div class="section-label">Share of Total Step Time (100% = 10.95 ms)</div>
        <div class="strip">{strip_segs}</div>
        {"".join(rows_html)}
      </div>
      <div class="takeaway">
        <strong>Reading the profile:</strong> All 6 Full-Attention layers combined take just <strong>3.9%</strong> of a short-context decode step, while MLP + GDN projections and state steps account for <strong>88.4%</strong> of GPU time.
      </div>
    </div></body></html>"""
    render_png("02_gpu_time_breakdown", html, 1280, 715)


def chart_03_pin_memory_test():
    s4k = HYBRID["ablations_4k"]["summary"]
    s16k = HYBRID["ablations_16k"]["summary"]

    rows = [
        (
            "Normal Run",
            "No intervention",
            [('24 GDN ON', 'on'), ('6 Attn ON', 'on')],
            f"{s4k['baseline']['exact_hits']}/30 at 4K &middot; {s16k['baseline']['exact_hits']}/3 at 16K",
            f"{s4k['baseline']['rate_pct']:.0f}%",
            "pass",
            "Passes all 10 random PINs across 10%, 50%, and 85% depths.",
        ),
        (
            "Erase All 24 GDN States at Readout",
            "Zeroed right before question (KV built with GDN)",
            [('24 GDN WIPED', 'wiped'), ('6 Attn ON', 'on')],
            f"{s4k['wipe_all_24_gdn']['exact_hits']}/30 at 4K &middot; {s16k['wipe_all_24_gdn']['exact_hits']}/3 at 16K",
            f"{s4k['wipe_all_24_gdn']['rate_pct']:.0f}%",
            "pass",
            "Readout succeeds 100% once the attention KV cache is populated.",
        ),
        (
            "Blind All 6 Attention Layers (&gt;64 tok)",
            "At readout; all 24 GDN states untouched",
            [('24 GDN ON', 'on'), ('6 Attn BLINDED', 'off')],
            f"{s4k['blind_attn_win64']['exact_hits']}/30 at 4K &middot; {s16k['blind_attn_win64']['exact_hits']}/3 at 16K",
            "0%",
            "fail",
            "0/33 exact or 3-digit hits from intact GDN scratchpads alone.",
        ),
        (
            "Turn Off Only Attention Layer 19",
            "1 of 30 layers zeroed throughout",
            [('24 GDN ON', 'on'), ('5 Attn ON', 'on'), ('L19 OFF', 'off')],
            f"{s4k['ablate_attn_L19']['exact_hits']}/30 at 4K &middot; {s16k['ablate_attn_L19']['exact_hits']}/3 at 16K",
            "0%",
            "fail",
            f"Outputs first 3 digits in {s4k['ablate_attn_L19']['prefix3_hits']}/30 trials (e.g. 770.), then stalls.",
        ),
    ]

    row_divs = []
    for title, sub, chips, ratio, pct_txt, status, proves in rows:
        card_cls = "row-card fail" if status == "fail" else "row-card"
        badge_cls = "badge badge-fail" if status == "fail" else "badge badge-pass"
        chip_html = "".join(f'<span class="chip mono chip-{cls}">{lbl}</span>' for lbl, cls in chips)
        row_divs.append(f"""
        <div class="{card_cls}">
          <div><div class="what-title">{title}</div><div class="what-sub">{sub}</div></div>
          <div class="chips">{chip_html}</div>
          <div class="output-val mono">{ratio}</div>
          <div style="text-align:center;"><span class="{badge_cls}">{pct_txt}</span></div>
          <div class="proves">{proves}</div>
        </div>""")

    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      {BASE_CSS}
      .canvas {{ width: 1360px; padding: 44px 52px; }}
      .header {{ margin-bottom: 26px; }}
      .title {{ font-size: 27px; margin-bottom: 8px; }}
      .subtitle {{ font-size: 15px; }}
      .step1-card {{ border: 1px solid #E5E7EB; border-radius: 12px; padding: 18px 22px; margin-bottom: 22px; }}
      .strip {{ display: flex; align-items: stretch; gap: 10px; margin-bottom: 12px; }}
      .seg {{ border-radius: 8px; padding: 11px 15px; display: flex; flex-direction: column; justify-content: center; }}
      .seg-filler-1 {{ flex: 1.05; background: #F8FAFC; border: 1px solid #E5E7EB; color: #6B7280; font-size: 13px; }}
      .seg-filler-2 {{ flex: 2.05; background: #F8FAFC; border: 1px solid #E5E7EB; color: #6B7280; font-size: 13px; }}
      .seg-tag {{ font-size: 10px; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase; margin-bottom: 4px; }}
      .seg-pin {{ flex: 1.5; background: #EFF6FF; border: 1.5px solid #2563EB; color: #1D4ED8; }}
      .seg-pin .seg-tag {{ color: #2563EB; }}
      .seg-pin-text {{ font-size: 13px; color: #1E3A8A; white-space: nowrap; }}
      .pin-hl {{ font-weight: 700; color: #1D4ED8; background: #DBEAFE; padding: 1px 4px; border-radius: 4px; }}
      .seg-query {{ flex: 1.1; background: #0F172A; border: 1px solid #0F172A; color: #FFFFFF; }}
      .seg-query .seg-tag {{ color: #94A3B8; }}
      .seg-query-text {{ font-size: 13px; color: #FFFFFF; white-space: nowrap; }}
      .step1-note {{ font-size: 13.5px; color: #4B5563; margin: 0; line-height: 1.45; }}
      .step1-note strong {{ color: #111827; font-weight: 600; }}
      .col-headers {{
        display: grid;
        grid-template-columns: 300px 250px 205px 70px 1fr;
        gap: 16px;
        padding: 0 20px 10px 20px;
        font-size: 10.5px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #6B7280;
      }}
      .rows {{ display: flex; flex-direction: column; gap: 10px; }}
      .row-card {{
        display: grid;
        grid-template-columns: 300px 250px 205px 70px 1fr;
        gap: 16px;
        align-items: center; padding: 14px 20px; border-radius: 10px; border: 1px solid #E5E7EB; background: #FFFFFF;
      }}
      .row-card.fail {{ background: #FEF2F2; border-color: #FECACA; }}
      .what-title {{ font-size: 14px; font-weight: 650; color: #111827; }}
      .what-sub {{ font-size: 12px; color: #6B7280; margin-top: 2px; }}
      .chips {{ display: flex; flex-wrap: wrap; gap: 6px; }}
      .chip {{ font-size: 11px; font-weight: 600; padding: 4px 8px; border-radius: 6px; border: 1px solid transparent; white-space: nowrap; }}
      .chip-on {{ background: #F1F5F9; border-color: #E2E8F0; color: #334155; }}
      .chip-wiped {{ background: #FFFBEB; border-color: #FDE68A; color: #B45309; }}
      .chip-off {{ background: #FEE2E2; border-color: #FCA5A5; color: #B91C1C; }}
      .output-val {{ font-size: 13px; font-weight: 700; color: #111827; }}
      .proves {{ font-size: 13px; line-height: 1.42; color: #374151; }}
      .row-card.fail .proves {{ color: #111827; font-weight: 500; }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">OLMICRO-2.7B &middot; MULTI-TRIAL HYBRID MEMORY ROBUSTNESS SWEEP</div>
        <h1 class="title">Where Exact Recall Lives at Readout (N = 30 at 4K + N = 3 at 16K)</h1>
        <p class="subtitle">We hid 10 random 6-digit PINs across 3 depths (10%, 50%, 85%) and 3 distinct filler domains, then switched parts of the model off.</p>
      </div>
      <div class="section-label">Step 1 &middot; Plant Made-Up 6-Digit PINs Across Diverse Contexts</div>
      <div class="step1-card">
        <div class="strip">
          <div class="seg seg-filler-1"><div class="seg-tag">Prompt Start</div><div>10% / 50% / 85% filler ...</div></div>
          <div class="seg seg-pin"><div class="seg-tag">Random PIN (x10)</div><div class="seg-pin-text mono">"code / key is <span class="pin-hl">770487</span> ..."</div></div>
          <div class="seg seg-filler-2"><div class="seg-tag">3 Domains</div><div>Logs / systems prose / ops reports ...</div></div>
          <div class="seg seg-query"><div class="seg-tag">Question</div><div class="seg-query-text mono">"...code is ___"</div></div>
        </div>
        <p class="step1-note"><strong>Why random 6-digit PINs?</strong> Zero training memorization. Note that GDN runs normally during prefill in the readout wipe test&mdash;isolating where the answer is read back from.</p>
      </div>
      <div class="section-label">Step 2 &middot; Measured Exact 6-Digit Recall Rates Across 33 Prompt Trials</div>
      <div class="col-headers">
        <div>Condition</div><div>Active Layers</div><div>Exact Hits</div><div style="text-align:center;">Rate</div><div>Empirical Finding</div>
      </div>
      <div class="rows">{"".join(row_divs)}</div>
      <div class="takeaway" style="margin-top:20px;">
        <strong>Takeaway:</strong> Once prefill builds the KV cache, wiping all 24 GDN states right before the question still yields <strong>33/33</strong> exact recall. Blinding Full Attention (&gt;64 tok) or zeroing Layer 19 drops exact recall to <strong>0/33</strong>.
      </div>
    </div></body></html>"""
    render_png("03_pin_memory_test", html, 1360, 815)


def chart_04_attention_layers():
    sweep_cards = []
    for s in HYBRID["context_sweep"]:
        k_lbl = f"{s['context_tokens']//1024}K"
        sec = s["mean_prefill_ms"] / 1000.0
        n_lbl = f"{s['hits']}/{s['total']} PASS"
        extra = " (n=1)" if s["total"] == 1 else ""
        sweep_cards.append(f"""
        <div class="sw-card">
          <div class="sw-top"><span class="sw-k">{k_lbl}</span><span class="sw-sec mono">{sec:.1f}s prefill</span></div>
          <div><span class="badge badge-pass">{n_lbl}{extra}</span></div>
        </div>""")

    s4k = HYBRID["ablations_4k"]["summary"]
    s16k = HYBRID["ablations_16k"]["summary"]
    layers = [4, 9, 14, 19, 24, 29]
    layer_cards = []
    for L in layers:
        key = f"ablate_attn_L{L}"
        st4 = s4k[key]
        hits4, tot4, rate4 = st4["exact_hits"], st4["total"], st4["rate_pct"]
        pref4 = st4["prefix3_hits"]

        if L == 19:
            cls = "layer-card fail"
            badge = '<span class="badge badge-fail">0% (CRITICAL)</span>'
            stat_line = f'4K: {hits4}/30 ({pref4}/30 3-digit) &middot; 16K: {s16k[key]["exact_hits"]}/3'
            role = "Required hub; 0/33 exact recalls without Layer 19"
        elif L == 24:
            cls = "layer-card warn"
            badge = f'<span class="badge badge-warn">{rate4:.1f}%</span>'
            stat_line = f'4K: {hits4}/30 exact &middot; 16K: {s16k[key]["exact_hits"]}/3'
            role = "2 edge misses at 4K (10% &amp; 85% depth); passes 3/3 at 16K"
        else:
            cls = "layer-card"
            badge = '<span class="badge badge-pass">100%</span>'
            stat_line = f'4K: {hits4}/{tot4} exact across all 3 depths'
            role = "Redundant for verbatim PIN retrieval"

        layer_cards.append(f"""
        <div class="{cls}">
          <div class="lc-head">
            <span class="lc-name">Layer {L} <span class="lc-sub">Zeroed</span></span>
            {badge}
          </div>
          <div class="lc-out mono">{stat_line}</div>
          <div class="lc-role">{role}</div>
        </div>""")

    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      {BASE_CSS}
      .canvas {{ width: 1280px; }}
      .sweep-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 24px; }}
      .sw-card {{ border: 1px solid #E5E7EB; border-radius: 10px; padding: 13px 15px; background: #FFFFFF; }}
      .sw-top {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }}
      .sw-k {{ font-size: 18px; font-weight: 700; color: #111827; }}
      .sw-sec {{ font-size: 12px; color: #6B7280; }}
      .layer-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
      .layer-card {{ border: 1px solid #E5E7EB; border-radius: 10px; padding: 15px 17px; background: #FFFFFF; }}
      .layer-card.fail {{ background: #FEF2F2; border-color: #FECACA; }}
      .layer-card.warn {{ background: #FFFBEB; border-color: #FDE68A; }}
      .lc-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
      .lc-name {{ font-size: 15px; font-weight: 700; color: #111827; }}
      .lc-sub {{ font-size: 12px; font-weight: 500; color: #6B7280; margin-left: 4px; }}
      .lc-out {{
        font-size: 12.2px; color: #334155; background: #F8FAFC; border: 1px solid #E2E8F0;
        border-radius: 6px; padding: 7px 9px; margin-bottom: 8px; white-space: nowrap;
      }}
      .layer-card.fail .lc-out {{ background: #FFFFFF; border-color: #FECACA; color: #111827; font-weight: 700; }}
      .layer-card.warn .lc-out {{ background: #FFFFFF; border-color: #FDE68A; color: #111827; font-weight: 600; }}
      .lc-role {{ font-size: 12.2px; color: #6B7280; line-height: 1.38; }}
      .layer-card.fail .lc-role {{ color: #B91C1C; font-weight: 600; }}
      .layer-card.warn .lc-role {{ color: #92400E; }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">OLMICRO-2.7B &middot; CONTEXT SCALING &amp; SINGLE-LAYER ATTENTION ABLATIONS</div>
        <h1 class="title">Baseline Recall (1K&ndash;32K) &amp; Turning Off Each Attention Layer (N = 30)</h1>
        <p class="subtitle">Zeroing each of the 6 Full-Attention layers individually across 30 prompts at 4K (and confirming L19 vs L24 at 16K).</p>
      </div>
      <div class="section-label">1 &middot; Unablated Context Scaling Sweep (Multi-PIN Pass Rates)</div>
      <div class="sweep-grid">{"".join(sweep_cards)}</div>
      <div class="section-label">2 &middot; Zeroing One Full-Attention Layer at a Time (4,096 Tokens &middot; N=30)</div>
      <div class="layer-grid">{"".join(layer_cards)}</div>
      <div class="takeaway">
        <strong>What stands out:</strong> Layers 4, 9, 14, and 29 survive 30/30 individually, and Layer 24 passes 28/30 (3/3 at 16K). Zeroing <strong>Layer 19</strong> causes 100% exact-recall failure across every depth and context tested (0/30 at 4K, 0/3 at 16K).
      </div>
    </div></body></html>"""
    render_png("04_all_attention_layers", html, 1280, 650)


def _ylgnbu_color(t: float) -> str:
    stops = [
        (0.00, (255, 255, 217)),
        (0.25, (199, 233, 180)),
        (0.50, (65, 182, 196)),
        (0.75, (34, 94, 168)),
        (1.00, (8, 29, 88)),
    ]
    t = max(0.0, min(1.0, t))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = (t - t0) / (t1 - t0)
            r = int(round(c0[0] + u * (c1[0] - c0[0])))
            g = int(round(c0[1] + u * (c1[1] - c0[1])))
            b = int(round(c0[2] + u * (c1[2] - c0[2])))
            return f"rgb({r},{g},{b})"
    return "rgb(8,29,88)"


def chart_05_gdn_horizons():
    gdn = HYBRID["gdn_decay"]
    summ = gdn["summary"]
    gdn_layers = gdn["layers"]
    p_meds = gdn["per_passage_medians"]

    cell_w, cell_h = 62, 20
    gap_x, gap_y = 3, 3
    left_m, top_m = 46, 12
    cols = 16
    rows = len(gdn_layers)
    svg_w = left_m + cols * (cell_w + gap_x) + 12
    svg_h = top_m + rows * (cell_h + gap_y) + 28

    # Plot direct 1,000-token retention (sqrt scale maps 0% -> 0.0, 25% -> 0.5, 100% -> 1.0 cleanly)
    svg_parts = []
    for r, entry in enumerate(gdn_layers):
        y = top_m + r * (cell_h + gap_y)
        svg_parts.append(
            f'<text x="{left_m - 10}" y="{y + cell_h/2 + 4:.1f}" text-anchor="end" '
            f'font-size="11.5" font-weight="600" fill="#4B5563" font-family="SF Mono, Menlo, monospace">L{entry["layer"]}</text>'
        )
        for c, ret_pct in enumerate(entry["retention_1k_pct"]):
            x = left_m + c * (cell_w + gap_x)
            t = math.sqrt(max(0.0, min(1.0, ret_pct / 100.0)))
            fill = _ylgnbu_color(t)
            svg_parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" rx="3" fill="{fill}" />'
            )
            if ret_pct >= 75.0:
                svg_parts.append(
                    f'<text x="{x + cell_w/2:.1f}" y="{y + cell_h/2 + 4:.1f}" text-anchor="middle" '
                    f'font-size="10.5" font-weight="700" fill="#FFFFFF" font-family="SF Mono, Menlo, monospace">{ret_pct:.0f}%</text>'
                )
    for c in range(cols):
        x = left_m + c * (cell_w + gap_x) + cell_w / 2
        y = top_m + rows * (cell_h + gap_y) + 16
        svg_parts.append(
            f'<text x="{x:.1f}" y="{y}" text-anchor="middle" '
            f'font-size="11.5" font-weight="600" fill="#4B5563" font-family="SF Mono, Menlo, monospace">H{c}</text>'
        )

    svg_grid = f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" style="display:block; margin:0 auto;">{"".join(svg_parts)}</svg>'

    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      {BASE_CSS}
      .canvas {{ width: 1280px; }}
      .stat-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 18px; }}
      .stat-card {{ border: 1px solid #E5E7EB; border-radius: 10px; padding: 14px 18px; background: #F8FAFC; }}
      .stat-num {{ font-size: 22px; font-weight: 700; color: #111827; margin-bottom: 3px; }}
      .stat-lbl {{ font-size: 12.8px; color: #4B5563; line-height: 1.4; }}
      .hm-card {{ border: 1px solid #E5E7EB; border-radius: 12px; padding: 18px 20px 14px 20px; }}
      .legend-bar {{
        display: flex; align-items: center; justify-content: space-between;
        margin-top: 10px; padding: 0 46px 0 46px; font-size: 12px; color: #6B7280;
      }}
      .ramp {{
        flex: 1; height: 10px; margin: 0 14px; border-radius: 999px;
        background: linear-gradient(90deg, rgb(255,255,217) 0%, rgb(199,233,180) 25%, rgb(65,182,196) 50%, rgb(34,94,168) 75%, rgb(8,29,88) 100%);
        border: 1px solid #E5E7EB;
      }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">OLMICRO-2.7B &middot; 384 GDN HEADS AVERAGED OVER 6 &times; 2,048-TOKEN DOMAINS (12,288 TOKENS)</div>
        <h1 class="title">How Much Signal Each GDN Scratchpad Keeps After 1,000 Tokens</h1>
        <p class="subtitle">Direct gate-retention measurement (<span class="mono">g^1000</span>) across systems prose, Python code, science, logs, math, and dialogue&mdash;without extrapolating from short probes.</p>
      </div>
      <div class="stat-grid">
        <div class="stat-card">
          <div class="stat-num mono">{summ['fast_lt10_tok']} / {summ['total_heads']} heads</div>
          <div class="stat-lbl"><strong>Fast Resetters (&lt;10 tok):</strong> Near-zero 1K retention; reset continuously on punctuation &amp; syntax ({summ['short_lt100_tok']}/384 &lt;100 tok).</div>
        </div>
        <div class="stat-card">
          <div class="stat-num mono">{summ['median_halflife_tok']:.1f} tokens</div>
          <div class="stat-lbl"><strong>Domain-Adaptive Median:</strong> Shorter on Python code ({p_meds['python_code']:.1f} tok) than science prose ({p_meds['science_narrative']:.1f} tok).</div>
        </div>
        <div class="stat-card" style="background:#EFF6FF; border-color:#BFDBFE;">
          <div class="stat-num mono" style="color:#1D4ED8;">{summ['heads_ge50pct_at_1k']} / {summ['total_heads']} (&ge;50% @ 1K)</div>
          <div class="stat-lbl"><strong>Long Buffers ({summ['heads_exceeding_2048_tok_hl']}/384 &gt;2K HL):</strong> Top anchors keep <strong>98.9%</strong> (L3&middot;H8), <strong>98.4%</strong> (L1&middot;H2), and <strong>89.2%</strong> (L10&middot;H2) at 1K.</div>
        </div>
      </div>
      <div class="hm-card">
        <div class="section-label">1,000-Token Signal Retention (<span class="mono">g^1000</span>, Highlighted &ge;75%) Across All 24 GDN Layers &times; 16 Heads</div>
        {svg_grid}
        <div class="legend-bar">
          <span class="mono">0% @ 1,000 tok (local-only)</span>
          <div class="ramp"></div>
          <span class="mono">{summ['max_retention_1k_pct']:.1f}% @ 1,000 tok ({summ['max_retention_2k_pct']:.1f}% @ 2,048 tok)</span>
        </div>
      </div>
    </div></body></html>"""
    render_png("05_gdn_memory_horizons", html, 1280, 960)


def chart_06_checkpoint_emergence():
    n = len(CKPTS)
    svg_w, svg_h = 1140, 280
    pad_l, pad_r, pad_t, pad_b = 70, 48, 48, 40
    plot_w = svg_w - pad_l - pad_r
    plot_h = svg_h - pad_t - pad_b

    def x_at(idx):
        return pad_l + (idx / (n - 1)) * plot_w

    def y_at(pct):
        return pad_t + plot_h * (1.0 - max(0.0, min(100.0, pct)) / 100.0)

    step_dx = plot_w / (n - 1)
    bands = f"""
      <rect x="{pad_l - 22}" y="{pad_t}" width="{4.5 * step_dx + 22}" height="{plot_h}" fill="#F8FAFC" />
      <rect x="{pad_l + 4.5 * step_dx}" y="{pad_t}" width="{1.0 * step_dx}" height="{plot_h}" fill="#FFFBEB" />
      <rect x="{pad_l + 5.5 * step_dx}" y="{pad_t}" width="{0.5 * step_dx + 22}" height="{plot_h}" fill="#ECFDF5" />
      <text x="{pad_l + 2.25 * step_dx}" y="16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#64748B">STAGE 1 &middot; PRETRAINING (0 &rarr; 422.5B)</text>
      <text x="{pad_l + 5.0 * step_dx}" y="16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#B45309">STAGE 2</text>
      <text x="{pad_l + 5.75 * step_dx + 10}" y="16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#059669">STAGE 3 (64K)</text>
    """

    grid_lines = []
    for tick in [0, 25, 50, 75, 100]:
        yy = y_at(tick)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{svg_w - pad_r}" y2="{yy:.1f}" stroke="#E5E7EB" stroke-width="1" />'
            f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#6B7280" font-family="SF Mono, Menlo, monospace">{tick}%</text>'
        )

    pts_ret = [(x_at(i), y_at(c["gdn_ret1k_max_pct"]), c["gdn_ret1k_max_pct"]) for i, c in enumerate(CKPTS)]
    pts_math = [(x_at(i), y_at(100.0 * c["math"]["hits"] / 6.0), c["math"]["hits"]) for i, c in enumerate(CKPTS)]

    poly_ret = " ".join(f"{px:.1f},{py:.1f}" for px, py, _ in pts_ret)
    poly_math = " ".join(f"{px:.1f},{py:.1f}" for px, py, _ in pts_math)

    marks = [
        f'<polyline points="{poly_ret}" fill="none" stroke="#2563EB" stroke-width="2.6" />',
        f'<polyline points="{poly_math}" fill="none" stroke="#059669" stroke-width="2.4" stroke-dasharray="6,4" />',
    ]
    x_names = ["Step 0", "5k (13B)", "20k (52B)", "60k (157B)", "S1 (422B)", "S2 (522B)", "S3 (622B)"]
    for i, ((px, py, rv), (_, my, mh), xnm) in enumerate(zip(pts_ret, pts_math, x_names)):
        marks.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.8" fill="#2563EB" stroke="#FFFFFF" stroke-width="1.5" />')
        r_yoff = -10 if i < 6 else 16
        r_xoff = 0 if i < 6 else -6
        marks.append(f'<text x="{px + r_xoff:.1f}" y="{py + r_yoff:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#1D4ED8" font-family="SF Mono, Menlo, monospace">{rv:.1f}%</text>')

        marks.append(f'<circle cx="{px:.1f}" cy="{my:.1f}" r="4.6" fill="#059669" stroke="#FFFFFF" stroke-width="1.5" />')
        m_yoff = -10 if i == 6 else (-10 if mh > 0 else -10)
        marks.append(f'<text x="{px:.1f}" y="{my + m_yoff:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#059669" font-family="SF Mono, Menlo, monospace">{mh}/6</text>')
        marks.append(f'<text x="{px:.1f}" y="{svg_h - 10}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#111827">{xnm}</text>')

    svg_chart = f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" style="display:block;">{bands}{"".join(grid_lines)}{"".join(marks)}</svg>'

    names = [
        "Step 0 (Init)", "Step 5k", "Step 20k", "Step 60k",
        "S1 Final (Pretrain)", "S2 Final (Mid-train)", "S3 Final (64K Ext)",
    ]
    rows_html = []
    for idx, (ck, nm) in enumerate(zip(CKPTS, names)):
        hl = ' style="background:#ECFDF5;"' if idx == 6 else (' style="background:#FFFBEB;"' if idx == 5 else "")
        ppl_str = f"{ck['mean_ppl']:,.0f}" if ck["mean_ppl"] > 100 else f"{ck['mean_ppl']:.2f}"
        pk_str = f"{ck['passkey_2k_hits']}/3 &middot; {ck['passkey_10k_hits']}/3"
        pk_col = "#059669" if ck["passkey_10k_hits"] == 3 else "#DC2626"
        ret_str = f"{ck['gdn_ret1k_max_pct']:.1f}% ({ck['gdn_heads_ge50_at_1k']}/64 &ge;50%)"
        rows_html.append(f"""
        <tr{hl}>
          <td class="td-b">{nm}</td>
          <td class="mono">{ck['tokens_b']:.1f} B</td>
          <td class="mono">{ppl_str}</td>
          <td class="mono">{ck['facts']['hits']}/6</td>
          <td class="mono" style="font-weight:700; color:{'#059669' if ck['math']['hits']>=4 else '#374151'};">{ck['math']['hits']}/6</td>
          <td class="mono">{ck['code']['hits']}/6</td>
          <td class="mono" style="color:{pk_col}; font-weight:700;">{pk_str}</td>
          <td class="mono" style="font-weight:700; color:{'#1D4ED8' if idx == 6 else '#111827'};">{ret_str}</td>
        </tr>""")

    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      {BASE_CSS}
      .canvas {{ width: 1280px; }}
      .chart-card {{ border: 1px solid #E5E7EB; border-radius: 12px; padding: 18px 22px 14px 22px; margin-bottom: 18px; }}
      .chart-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
      .legend {{ display: flex; gap: 18px; font-size: 12px; color: #374151; font-weight: 600; }}
      .lg-item {{ display: flex; align-items: center; gap: 6px; }}
      .lg-swatch {{ width: 16px; height: 3px; display: inline-block; }}
      table {{ width: 100%; border-collapse: collapse; border: 1px solid #E5E7EB; border-radius: 10px; overflow: hidden; font-size: 12.8px; }}
      th {{
        text-align: left; font-size: 10.5px; font-weight: 700; letter-spacing: 0.07em;
        text-transform: uppercase; color: #6B7280; background: #F8FAFC; padding: 10px 12px; border-bottom: 1px solid #E5E7EB;
      }}
      td {{ padding: 9px 12px; border-bottom: 1px solid #F1F5F9; color: #374151; }}
      tr:last-child td {{ border-bottom: none; }}
      .td-b {{ font-weight: 650; color: #111827; }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">OLMICRO-275M &middot; MULTI-PROMPT EMERGENCE ARCHAEOLOGY (7 CHECKPOINTS)</div>
        <h1 class="title">When Recall, Arithmetic, and 1K-Token GDN Retention Turn On</h1>
        <p class="subtitle">Evaluated across 6 facts, 6 math problems, 6 Python prompts, 6 passkeys (2K &amp; 10K), 3 PPL passages, and 3 &times; 1,024-token decay runs.</p>
      </div>
      <div class="chart-card">
        <div class="chart-top">
          <div class="section-label" style="margin:0;">Peak 1K-Token GDN Retention vs. Math Word-Problem Accuracy (%)</div>
          <div class="legend">
            <div class="lg-item"><span class="lg-swatch" style="background:#2563EB;"></span>Peak Head Retention @ 1K tok (%)</div>
            <div class="lg-item"><span class="lg-swatch" style="border-top:2.5px dashed #059669;"></span>Math Suite Accuracy (/6)</div>
          </div>
        </div>
        {svg_chart}
      </div>
      <table>
        <thead>
          <tr><th>Checkpoint</th><th>Tokens</th><th>Mean PPL (3 pass.)</th><th>Facts</th><th>Math</th><th>Code</th><th>Passkey (2K &middot; 10K)</th><th>Peak 1K Retention (&ge;50% Heads)</th></tr>
        </thead>
        <tbody>{"".join(rows_html)}</tbody>
      </table>
    </div></body></html>"""
    render_png("06_checkpoint_emergence", html, 1280, 825)


def chart_00_x_hero():
    s4k = HYBRID["ablations_4k"]["summary"]
    s16k = HYBRID["ablations_16k"]["summary"]

    w_hits = s4k["wipe_all_24_gdn"]["exact_hits"] + s16k["wipe_all_24_gdn"]["exact_hits"]
    b_hits = s4k["blind_attn_win64"]["exact_hits"] + s16k["blind_attn_win64"]["exact_hits"]

    layers = [4, 9, 14, 19, 24, 29]
    layer_cards = []
    for L in layers:
        st4 = s4k[f"ablate_attn_L{L}"]
        h4, t4 = st4["exact_hits"], st4["total"]
        if L == 19:
            h16, t16 = s16k["ablate_attn_L19"]["exact_hits"], s16k["ablate_attn_L19"]["total"]
            layer_cards.append(f"""
            <div class="lk-card lk-fail">
              <div class="lk-top"><span class="lk-name">L{L}</span><span class="badge badge-fail">FAIL</span></div>
              <div class="lk-score mono">{h4}/{t4} &middot; {h16}/{t16} <span class="lk-sm">(16K)</span></div>
              <div class="lk-note">breaks recall</div>
            </div>""")
        elif L == 24:
            h16, t16 = s16k["ablate_attn_L24"]["exact_hits"], s16k["ablate_attn_L24"]["total"]
            layer_cards.append(f"""
            <div class="lk-card lk-warn">
              <div class="lk-top"><span class="lk-name">L{L}</span><span class="badge badge-warn">93%</span></div>
              <div class="lk-score mono">{h4}/{t4}</div>
              <div class="lk-note">{h16}/{t16} at 16K</div>
            </div>""")
        else:
            layer_cards.append(f"""
            <div class="lk-card lk-pass">
              <div class="lk-top"><span class="lk-name">L{L}</span><span class="badge badge-pass">PASS</span></div>
              <div class="lk-score mono">{h4}/{t4}</div>
              <div class="lk-note">survives</div>
            </div>""")

    arrow = '<svg width="26" height="16" viewBox="0 0 26 16" style="flex-shrink:0;"><line x1="2" y1="8" x2="20" y2="8" stroke="#64748B" stroke-width="2" stroke-linecap="round"/><polyline points="15,3 21,8 15,13" fill="none" stroke="#64748B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>'

    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      {BASE_CSS}
      .canvas {{ width: 1200px; height: 675px; padding: 38px 48px 30px 48px; display: flex; flex-direction: column; justify-content: space-between; }}
      .header {{ margin-bottom: 0; }}
      .title {{ font-size: 28px; margin-bottom: 6px; }}
      .subtitle {{ font-size: 14.5px; color: #4B5563; }}

      .arch-wrap {{
        border: 1px solid #E5E7EB;
        border-radius: 14px;
        padding: 24px 26px 20px 26px;
        background: #FFFFFF;
      }}
      .arch-row {{
        display: grid;
        grid-template-columns: 1fr 26px 1fr 26px 1fr 26px 1fr 26px 1fr;
        align-items: center;
        gap: 6px;
      }}
      .blk {{
        border-radius: 10px;
        padding: 18px 10px;
        text-align: center;
        color: #FFFFFF;
        font-weight: 700;
        font-size: 15px;
        line-height: 1.25;
      }}
      .blk-gdn {{ background: #0F2933; }}
      .blk-attn {{ background: #E11D48; }}

      .brackets {{
        display: grid;
        grid-template-columns: 4fr 1fr;
        gap: 28px;
        margin-top: 12px;
      }}
      .br-side {{
        display: flex;
        flex-direction: column;
        align-items: center;
        text-align: center;
      }}
      .br-line {{
        width: 100%;
        height: 10px;
        border: 1.5px solid #94A3B8;
        border-top: none;
        border-bottom-left-radius: 6px;
        border-bottom-right-radius: 6px;
        margin-bottom: 9px;
      }}
      .br-line.attn {{ border-color: #FDA4AF; }}
      .br-desc {{ font-size: 12.5px; color: #4B5563; margin-bottom: 6px; }}
      .br-pill {{
        font-size: 12px;
        font-weight: 700;
        padding: 4px 12px;
        border-radius: 999px;
        display: inline-block;
      }}
      .br-pill-pass {{ background: #ECFDF5; color: #059669; border: 1px solid #A7F3D0; }}
      .br-pill-fail {{ background: #FFF1F2; color: #E11D48; border: 1px solid #FECDD3; }}

      .knock-wrap {{ }}
      .lk-grid {{
        display: grid;
        grid-template-columns: repeat(6, 1fr);
        gap: 10px;
      }}
      .lk-card {{
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 12px 13px;
        background: #FFFFFF;
      }}
      .lk-pass {{ background: #F8FAFC; }}
      .lk-warn {{ background: #FFFBEB; border-color: #FDE68A; }}
      .lk-fail {{ background: #FFF1F2; border: 1.8px solid #E11D48; }}
      .lk-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
      .lk-name {{ font-size: 14px; font-weight: 700; color: #111827; }}
      .lk-score {{ font-size: 16px; font-weight: 700; color: #111827; margin-bottom: 2px; }}
      .lk-fail .lk-score {{ color: #BE123C; font-size: 14.5px; }}
      .lk-sm {{ font-size: 11px; font-weight: 600; color: #9F1239; }}
      .lk-note {{ font-size: 11.5px; color: #6B7280; }}
      .lk-fail .lk-note {{ color: #BE123C; font-weight: 600; }}

      .footer {{
        font-size: 12px;
        color: #6B7280;
        display: flex;
        justify-content: space-between;
        border-top: 1px solid #F1F5F9;
        padding-top: 10px;
      }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">OLMICRO-2.7B &middot; 4:1 HYBRID ARCHITECTURE DISSECTION</div>
        <h1 class="title">Olmicro-2.7B&rsquo;s 4:1 Hybrid Pattern &mdash; Tested With Knockouts</h1>
        <p class="subtitle">33 buried-PIN trials (30 at 4K + 3 at 16K) on a custom zero-ROCm Vulkan engine (AMD R9700)</p>
      </div>

      <div class="arch-wrap">
        <div class="arch-row">
          <div class="blk blk-gdn">Gated<br>DeltaNet</div>{arrow}
          <div class="blk blk-gdn">Gated<br>DeltaNet</div>{arrow}
          <div class="blk blk-gdn">Gated<br>DeltaNet</div>{arrow}
          <div class="blk blk-gdn">Gated<br>DeltaNet</div>{arrow}
          <div class="blk blk-attn">Full<br>Attention</div>
        </div>
        <div class="brackets">
          <div class="br-side">
            <div class="br-line"></div>
            <div class="br-desc"><strong>24 GDN layers</strong> &middot; Fixed scratchpad state (repeated 6&times;)</div>
            <div class="br-pill br-pill-pass mono">Wiped at readout &rarr; {w_hits}/33 pass</div>
          </div>
          <div class="br-side">
            <div class="br-line attn"></div>
            <div class="br-desc"><strong>6 Attn layers</strong> &middot; KV cache</div>
            <div class="br-pill br-pill-fail mono">Blinded (&gt;64 tok) &rarr; {b_hits}/33</div>
          </div>
        </div>
      </div>

      <div class="knock-wrap">
        <div class="section-label">Zeroing One Full-Attention Layer at a Time (N = 30 at 4K)</div>
        <div class="lk-grid">{"".join(layer_cards)}</div>
      </div>

      <div class="footer mono">
        <span>github.com/harsha-gouru/olmicro-vk</span>
        <span>22 GLSL shaders (zero ROCm) &middot; 187.6 tok/s speculative 2.7B (128/128 lossless)</span>
      </div>
    </div></body></html>"""
    render_png("00_x_hero_4to1", html, 1200, 675)


def chart_07_cross_scale():
    cs = json.loads((DATA_DIR / "results_cross_scale.json").read_text())
    scales_order = ["275M", "450M", "810M", "1.4B", "2.7B"]

    svg_w, svg_h = 1140, 395
    left_x, right_x = 175, 985
    plot_w = right_x - left_x
    top_y = 48
    row_h = 64

    def px(rel):
        return left_x + rel * plot_w

    zx0 = px(0.56)
    zx1 = px(0.735)
    parts = [
        f'<rect x="{zx0:.1f}" y="26" width="{zx1 - zx0:.1f}" height="{len(scales_order) * row_h + 10}" rx="8" fill="#FFF1F2" stroke="#FECDD3" stroke-width="1" />',
        f'<text x="{(zx0+zx1)/2:.1f}" y="18" text-anchor="middle" font-size="10.5" font-weight="700" fill="#BE123C">60&ndash;70% DEPTH BOTTLENECK ZONE (&ge;450M)</text>',
        '<text x="10" y="18" font-size="10.5" font-weight="700" fill="#6B7280">MODEL SCALE</text>',
        '<text x="1062" y="18" text-anchor="middle" font-size="10.5" font-weight="700" fill="#6B7280">WIPE GDN @ READOUT</text>',
    ]

    for pct_tick in [0.0, 0.25, 0.50, 0.75, 1.0]:
        tx = px(pct_tick)
        parts.append(f'<line x1="{tx:.1f}" y1="28" x2="{tx:.1f}" y2="{top_y + len(scales_order)*row_h - 14}" stroke="#F1F5F9" stroke-width="1" />')
        parts.append(f'<text x="{tx:.1f}" y="{top_y + len(scales_order)*row_h + 6}" text-anchor="middle" font-size="11" fill="#6B7280" font-family="SF Mono, Menlo, monospace">{int(pct_tick*100)}% depth</text>')

    for idx, name in enumerate(scales_order):
        sc = cs["scales"][name]
        cy = top_y + idx * row_h + 22
        n_l = sc["n_layers"]
        summ = sc["summary"]
        wg = summ["wipe_all_gdn"]

        parts.append(f'<text x="10" y="{cy - 2}" font-size="14.5" font-weight="700" fill="#111827">{name}</text>')
        parts.append(f'<text x="10" y="{cy + 14}" font-size="11.5" fill="#6B7280" font-family="SF Mono, Menlo, monospace">{n_l} layers &middot; {len(sc["full_attn_layers"])} attn &middot; N={summ["baseline"]["total"]}</text>')
        parts.append(f'<line x1="{left_x}" y1="{cy}" x2="{right_x}" y2="{cy}" stroke="#E5E7EB" stroke-width="2" />')

        w_exact, w_tot = wg["exact_hits"], wg["total"]
        w_bg = "#ECFDF5" if w_exact == w_tot else "#FEF2F2"
        w_fg = "#059669" if w_exact == w_tot else "#DC2626"
        w_bd = "#A7F3D0" if w_exact == w_tot else "#FECACA"
        parts.append(f'<rect x="1012" y="{cy - 15}" width="100" height="30" rx="8" fill="{w_bg}" stroke="{w_bd}" stroke-width="1" />')
        parts.append(f'<text x="1062" y="{cy + 4}" text-anchor="middle" font-size="12" font-weight="700" fill="{w_fg}" font-family="SF Mono, Menlo, monospace">{w_exact}/{w_tot}</text>')

        for L, rel in zip(sc["full_attn_layers"], sc["rel_depths"]):
            st = summ[f"ablate_attn_L{L}"]
            hits, tot = st["exact_hits"], st["total"]
            cx = px(rel)
            if hits == 0:
                bg, bd, fg = "#E11D48", "#BE123C", "#FFFFFF"
            elif hits < tot:
                bg, bd, fg = "#FFFBEB", "#F59E0B", "#92400E"
            else:
                bg, bd, fg = "#ECFDF5", "#10B981", "#065F46"

            pw, ph = 86, 38
            parts.append(f'<rect x="{cx - pw/2:.1f}" y="{cy - ph/2}" width="{pw}" height="{ph}" rx="8" fill="{bg}" stroke="{bd}" stroke-width="1.5" />')
            parts.append(f'<text x="{cx:.1f}" y="{cy - 3}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{fg}">L{L} ({int(round(rel*100))}%)</text>')
            parts.append(f'<text x="{cx:.1f}" y="{cy + 12}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{fg}" font-family="SF Mono, Menlo, monospace">{hits}/{tot}</text>')

    svg_diagram = f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" style="display:block; margin:0 auto;">{"".join(parts)}</svg>'

    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      {BASE_CSS}
      .canvas {{ width: 1280px; }}
      .card {{ border: 1px solid #E5E7EB; border-radius: 12px; padding: 20px 22px 14px 22px; }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">OLMICRO FAMILY SCALING &middot; ALL 5 MODEL SIZES (275M &rarr; 2.7B) AT 4,096 TOKENS</div>
        <h1 class="title">Single-Layer Retrieval Bottleneck Emerges Around 60&ndash;70% Depth Across Scales</h1>
        <p class="subtitle">Each node shows exact 6-digit PIN recall survival when that Full-Attention layer is zeroed individually (<span class="mono">N=15</span> for 275M&ndash;1.4B; <span class="mono">N=30</span> for 2.7B; baseline is 100% on all 5).</p>
      </div>
      <div class="card">
        {svg_diagram}
      </div>
      <div class="takeaway">
        <strong>Scaling pattern:</strong> With 2 attention layers (<code>275M</code>), both <code>L4</code> and <code>L9</code> are required. Starting at 3+ attention layers (<code>450M, 810M, 1.4B, 2.7B</code>), one penultimate-zone layer at <strong>60&ndash;70% depth</strong> becomes the sole 0% knockout bottleneck while earlier and final attention layers stay 93&ndash;100% redundant. Note that <code>1.4B</code> still relies partially on GDN state at readout (<code>2/15</code>).
      </div>
    </div></body></html>"""
    render_png("07_cross_scale_bottleneck", html, 1280, 685)


def chart_08_trajectory():
    tr = json.loads((DATA_DIR / "results_trajectory_2_7b.json").read_text())
    cs = json.loads((DATA_DIR / "results_cross_scale.json").read_text())
    ckpts = tr["checkpoints"]

    cond_rows = [
        ("baseline", "Baseline (Unablated)"),
        ("ablate_attn_L4", "Zero Attention L4 (13%)"),
        ("ablate_attn_L9", "Zero Attention L9 (30%)"),
        ("ablate_attn_L14", "Zero Attention L14 (47%)"),
        ("ablate_attn_L19", "Zero Attention L19 (63%)"),
        ("ablate_attn_L24", "Zero Attention L24 (80%)"),
        ("ablate_attn_L29", "Zero Attention L29 (97%)"),
        ("wipe_all_24_gdn", "Wipe All 24 GDN @ Readout"),
    ]

    hdr_cells = "".join(
        f'<th class="c-th"><div>{c["label"]}</div><div class="th-sub mono">{c["stage"]}</div></th>'
        for c in ckpts
    )

    body_rows = []
    for key, label in cond_rows:
        row_style = ' style="border-top:2px solid #E5E7EB;"' if key == "wipe_all_24_gdn" else ""
        cells = []
        for ck in ckpts:
            st = ck["summary_2k"].get(key)
            if st is None:
                cells.append('<td class="td-na mono">&mdash;</td>')
            else:
                hits, tot = st["exact_hits"], st["total"]
                if hits == 0:
                    cls = "cell-fail"
                elif hits < tot:
                    cls = "cell-warn" if hits >= 6 else "cell-mid"
                else:
                    cls = "cell-pass"
                sub = ""
                if key == "ablate_attn_L19" and ck["summary_8k"]:
                    s8 = ck["summary_8k"]["ablate_attn_L19"]
                    sub = f'<div class="cell-sub">8K: {s8["exact_hits"]}/{s8["total"]}</div>'
                cells.append(f'<td class="td-c"><div class="pill {cls} mono">{hits}/{tot}{sub}</div></td>')
        lbl_cls = "td-lbl bld" if key in ("ablate_attn_L19", "wipe_all_24_gdn") else "td-lbl"
        body_rows.append(f'<tr{row_style}><td class="{lbl_cls}">{label}</td>{"".join(cells)}</tr>')

    m275_cells = []
    for ck in cs["ckpts_275m"]:
        s = ck["summary"]
        b, l4, l9 = s["baseline"]["exact_hits"], s["ablate_attn_L4"]["exact_hits"], s["ablate_attn_L9"]["exact_hits"]
        m275_cells.append(f"""
        <div class="m-card">
          <div class="m-top">{ck['label']} <span class="mono m-tok">({ck['tokens_b']:.0f}B)</span></div>
          <div class="m-vals mono">Base <strong>{b}/15</strong> &middot; L4 <span class="{'m-red' if l4<=1 else 'm-grn'}">{l4}/15</span> &middot; L9 <span class="{'m-red' if l9<=1 else ('m-amb' if l9<15 else 'm-grn')}">{l9}/15</span></div>
        </div>""")

    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      {BASE_CSS}
      .canvas {{ width: 1320px; }}
      .tbl-card {{ border: 1px solid #E5E7EB; border-radius: 12px; padding: 16px 18px; background: #FFFFFF; margin-bottom: 18px; }}
      table {{ width: 100%; border-collapse: collapse; }}
      th {{ text-align: left; font-size: 11px; font-weight: 700; color: #374151; padding: 6px 8px 10px 8px; border-bottom: 1px solid #E5E7EB; }}
      .c-th {{ text-align: center; }}
      .th-sub {{ font-size: 10px; font-weight: 500; color: #6B7280; margin-top: 2px; }}
      td {{ padding: 6px 6px; border-bottom: 1px solid #F1F5F9; }}
      tr:last-child td {{ border-bottom: none; }}
      .td-lbl {{ font-size: 12.8px; color: #374151; width: 230px; }}
      .td-lbl.bld {{ font-weight: 700; color: #111827; }}
      .td-c {{ text-align: center; }}
      .td-na {{ text-align: center; color: #CBD5E1; font-size: 13px; }}
      .pill {{ border-radius: 7px; padding: 6px 4px; font-size: 12.5px; font-weight: 700; }}
      .cell-pass {{ background: #ECFDF5; color: #059669; }}
      .cell-warn {{ background: #FFFBEB; color: #B45309; }}
      .cell-mid  {{ background: #FFEDD5; color: #C2410C; }}
      .cell-fail {{ background: #FFF1F2; color: #E11D48; border: 1px solid #FECDD3; }}
      .cell-sub {{ font-size: 10px; font-weight: 600; margin-top: 1px; color: #9F1239; }}

      .m-wrap {{ border: 1px solid #E5E7EB; border-radius: 12px; padding: 14px 18px; background: #F8FAFC; }}
      .m-grid {{ display: grid; grid-template-columns: repeat(7, 1fr); gap: 8px; }}
      .m-card {{ background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 8px; padding: 8px 9px; }}
      .m-top {{ font-size: 11.5px; font-weight: 700; color: #111827; margin-bottom: 4px; }}
      .m-tok {{ font-size: 10.5px; font-weight: 500; color: #6B7280; }}
      .m-vals {{ font-size: 10.5px; color: #4B5563; line-height: 1.35; }}
      .m-red {{ color: #E11D48; font-weight: 700; }}
      .m-amb {{ color: #D97706; font-weight: 700; }}
      .m-grn {{ color: #059669; font-weight: 700; }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">OLMICRO-2.7B &amp; 275M &middot; TRAINING EMERGENCE TRAJECTORY (STAGE 1 &rarr; STAGE 3)</div>
        <h1 class="title">How Retrieval Specialization Forms Across Pretraining &amp; Long-Context Extension</h1>
        <p class="subtitle">Exact 6-digit PIN recall across 8 snapshots of <code>2.7B</code> (<span class="mono">N=9</span> at 2K, plus <span class="mono">N=3</span> at 8K on stage boundaries) and 7 snapshots of <code>275M</code> (<span class="mono">N=15</span> at 2K).</p>
      </div>
      <div class="tbl-card">
        <div class="section-label">1 &middot; Olmicro-2.7B Layer &amp; GDN-Readout Ablations From Step 5,000 Through Stage 3 Final</div>
        <table>
          <thead><tr><th>Condition (2K Context &middot; N=9)</th>{hdr_cells}</tr></thead>
          <tbody>{"".join(body_rows)}</tbody>
        </table>
      </div>
      <div class="m-wrap">
        <div class="section-label">2 &middot; Olmicro-275M Mirror Trajectory (L4 Dominates Early Stage 1; L9 Recruited Late Stage 1 &rarr; Stage 2)</div>
        <div class="m-grid">{"".join(m275_cells)}</div>
      </div>
      <div class="takeaway" style="margin-top:16px;">
        <strong>Two distinct timescales:</strong> At <code>2.7B</code> step 5k, recall needs <code>L4</code>, <code>L9</code>, <code>L19</code>, and GDN state (all <code>0/9</code>). By step 20k, attention specialization locks permanently onto <strong>Layer 19</strong> (before Stage 2 or Stage 3), whereas GDN readout decoupling finishes gradually across Stage 1&rarr;3 (<code>0/9 &rarr; 3/9 &rarr; 7/9 &rarr; 9/9</code>).
      </div>
    </div></body></html>"""
    render_png("08_layer19_emergence_trajectory", html, 1320, 845)


if __name__ == "__main__":
    chart_00_x_hero()
    chart_01_vulkan_speedup()
    chart_02_gpu_breakdown()
    chart_03_pin_memory_test()
    chart_04_attention_layers()
    chart_05_gdn_horizons()
    chart_06_checkpoint_emergence()
    chart_07_cross_scale()
    chart_08_trajectory()
