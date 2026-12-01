#!/usr/bin/env python3
"""Render 6 single-focus, minimal white-background 2x Retina PNG charts for README & docs."""

import json
import math
import statistics
import subprocess
from pathlib import Path

ROOT = pathlib_root = Path(__file__).resolve().parent.parent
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
        ("275M Optimized", "22 GLSL shaders + GPU argmax", 596.1, "#475569", "596.1 tok/s", "5.55x faster"),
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
      .bar-track {{
        position: relative;
        height: 28px;
        background: #F8FAFC;
        border-radius: 6px;
      }}
      .roofline {{
        position: absolute;
        top: -6px;
        bottom: -6px;
        width: 0;
        border-left: 1.8px dashed #D97706;
        z-index: 2;
      }}
      .bar-fill {{
        height: 100%;
        border-radius: 6px;
        position: relative;
        z-index: 1;
      }}
      .bar-val {{
        position: absolute;
        top: 50%;
        transform: translateY(-50%);
        font-size: 12.5px;
        font-weight: 700;
        color: #111827;
        background: #F8FAFC;
        padding: 2px 6px;
        border-radius: 5px;
        white-space: nowrap;
        z-index: 3;
      }}
      .tag {{
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", Arial, sans-serif;
        font-size: 11px;
        font-weight: 600;
        color: #1D4ED8;
        background: #EFF6FF;
        padding: 2px 7px;
        border-radius: 999px;
        margin-left: 6px;
      }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">OLMICRO_VK &middot; ZERO ROCM VULKAN ENGINE (AMD R9700 32 GB)</div>
        <h1 class="title">Decode Throughput & Breaking the Dense 126 tok/s Ceiling</h1>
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
        f'<div style="width:{pct}%; background:{col}; height:100%;" title="{name}"></div>'
        for name, pct, col, _ in parts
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
          <div class="r-track">
            <div class="r-fill" style="width:{w:.2f}%; background:{col};"></div>
          </div>
          <div class="r-pct mono">{pct:.1f}%</div>
        </div>""")

    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      {BASE_CSS}
      .canvas {{ width: 1280px; }}
      .card {{
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 20px 24px;
      }}
      .strip {{
        display: flex;
        height: 16px;
        border-radius: 8px;
        overflow: hidden;
        gap: 2px;
        margin-bottom: 20px;
        background: #F1F5F9;
      }}
      .row {{
        display: grid;
        grid-template-columns: 380px 1fr 74px;
        gap: 18px;
        align-items: center;
        padding: 9px 0;
        border-bottom: 1px solid #F1F5F9;
      }}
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
    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      {BASE_CSS}
      .canvas {{ width: 1360px; padding: 44px 52px; }}
      .header {{ margin-bottom: 28px; }}
      .title {{ font-size: 28px; margin-bottom: 8px; }}
      .subtitle {{ font-size: 15px; }}
      .step1-card {{
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 20px 22px;
        margin-bottom: 24px;
      }}
      .strip {{
        display: flex;
        align-items: stretch;
        gap: 10px;
        margin-bottom: 14px;
      }}
      .seg {{
        border-radius: 8px;
        padding: 12px 16px;
        display: flex;
        flex-direction: column;
        justify-content: center;
      }}
      .seg-filler-1 {{ flex: 1.05; background: #F8FAFC; border: 1px solid #E5E7EB; color: #6B7280; font-size: 13px; }}
      .seg-filler-2 {{ flex: 2.15; background: #F8FAFC; border: 1px solid #E5E7EB; color: #6B7280; font-size: 13px; }}
      .seg-tag {{ font-size: 10px; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase; margin-bottom: 4px; }}
      .seg-pin {{ flex: 1.45; background: #EFF6FF; border: 1.5px solid #2563EB; color: #1D4ED8; }}
      .seg-pin .seg-tag {{ color: #2563EB; }}
      .seg-pin-text {{ font-size: 13.5px; color: #1E3A8A; white-space: nowrap; }}
      .pin-hl {{ font-weight: 700; color: #1D4ED8; background: #DBEAFE; padding: 1px 4px; border-radius: 4px; }}
      .seg-query {{ flex: 1.1; background: #0F172A; border: 1px solid #0F172A; color: #FFFFFF; }}
      .seg-query .seg-tag {{ color: #94A3B8; }}
      .seg-query-text {{ font-size: 13.5px; color: #FFFFFF; white-space: nowrap; }}
      .step1-note {{ font-size: 13.5px; color: #4B5563; margin: 0; line-height: 1.45; }}
      .step1-note strong {{ color: #111827; font-weight: 600; }}
      .col-headers {{
        display: grid;
        grid-template-columns: 270px 260px 215px 72px 1fr;
        gap: 16px;
        padding: 0 20px 10px 20px;
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #6B7280;
      }}
      .rows {{ display: flex; flex-direction: column; gap: 10px; }}
      .row-card {{
        display: grid;
        grid-template-columns: 270px 260px 215px 72px 1fr;
        gap: 16px;
        align-items: center;
        padding: 15px 20px;
        border-radius: 10px;
        border: 1px solid #E5E7EB;
        background: #FFFFFF;
      }}
      .row-card.fail {{ background: #FEF2F2; border-color: #FECACA; }}
      .what-title {{ font-size: 14.5px; font-weight: 650; color: #111827; }}
      .what-sub {{ font-size: 12.5px; color: #6B7280; margin-top: 2px; }}
      .chips {{ display: flex; flex-wrap: wrap; gap: 6px; }}
      .chip {{
        font-size: 11px; font-weight: 600; padding: 4px 8px;
        border-radius: 6px; border: 1px solid transparent; white-space: nowrap;
      }}
      .chip-on {{ background: #F1F5F9; border-color: #E2E8F0; color: #334155; }}
      .chip-wiped {{ background: #FFFBEB; border-color: #FDE68A; color: #B45309; }}
      .chip-off {{ background: #FEE2E2; border-color: #FCA5A5; color: #B91C1C; }}
      .output-val {{ font-size: 14.5px; font-weight: 700; color: #111827; }}
      .output-note {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", Arial, sans-serif; font-size: 12px; font-weight: 400; color: #6B7280; margin-left: 4px; }}
      .proves {{ font-size: 13.5px; line-height: 1.42; color: #374151; }}
      .row-card.fail .proves {{ color: #111827; font-weight: 500; }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">OLMICRO-2.7B &middot; HYBRID MEMORY EXPERIMENT</div>
        <h1 class="title">How We Found Where Exact Memory Lives</h1>
        <p class="subtitle">We hid a random made-up 6-digit PIN inside a long wall of filler text, then turned off parts of the model's brain right before asking for it.</p>
      </div>
      <div class="section-label">Step 1 &middot; Plant a Random Secret</div>
      <div class="step1-card">
        <div class="strip">
          <div class="seg seg-filler-1"><div class="seg-tag">Prompt Start</div><div>25% Filler text ...</div></div>
          <div class="seg seg-pin"><div class="seg-tag">Planted PIN</div><div class="seg-pin-text mono">"code for Vault-9 is <span class="pin-hl">739418</span>"</div></div>
          <div class="seg seg-filler-2"><div class="seg-tag">Long Gap</div><div>75% More filler text (up to 32,000 tokens) ...</div></div>
          <div class="seg seg-query"><div class="seg-tag">Question</div><div class="seg-query-text mono">"...Vault-9 is ___"</div></div>
        </div>
        <p class="step1-note"><strong>Why 739418?</strong> It's a made-up number never seen in training&mdash;the model can't guess it. Getting it right proves real lookup.</p>
      </div>
      <div class="section-label">Step 2 &middot; Four Surgical Tests (At 4,096 Tokens)</div>
      <div class="col-headers">
        <div>What We Did</div><div>Brain State</div><div>Model Output</div><div style="text-align:center;">Result</div><div>What It Proves</div>
      </div>
      <div class="rows">
        <div class="row-card">
          <div><div class="what-title">Normal Run</div><div class="what-sub">Nothing touched</div></div>
          <div class="chips"><span class="chip mono chip-on">24 GDN ON</span><span class="chip mono chip-on">6 Attn ON</span></div>
          <div><span class="output-val mono">739418</span></div>
          <div style="text-align:center;"><span class="badge badge-pass">PASS</span></div>
          <div class="proves">Passes 5/5 times from 1K to 32K tokens.</div>
        </div>
        <div class="row-card">
          <div><div class="what-title">Erase All 24 GDN Scratchpads</div><div class="what-sub">Zeroed before question</div></div>
          <div class="chips"><span class="chip mono chip-wiped">24 GDN WIPED</span><span class="chip mono chip-on">6 Attn ON</span></div>
          <div><span class="output-val mono">739418</span></div>
          <div style="text-align:center;"><span class="badge badge-pass">PASS</span></div>
          <div class="proves">Still gets every digit&mdash;GDN wasn't holding the PIN.</div>
        </div>
        <div class="row-card fail">
          <div><div class="what-title">Blind All 6 Attention Layers</div><div class="what-sub">Last 64 tokens only</div></div>
          <div class="chips"><span class="chip mono chip-on">24 GDN ON</span><span class="chip mono chip-off">6 Attn BLINDED</span></div>
          <div><span class="output-val mono">9. As recorded...</span></div>
          <div style="text-align:center;"><span class="badge badge-fail">FAIL</span></div>
          <div class="proves">GDN alone loses the exact number completely.</div>
        </div>
        <div class="row-card fail">
          <div><div class="what-title">Turn Off Only Attention Layer 19</div><div class="what-sub">1 of 30 layers zeroed</div></div>
          <div class="chips"><span class="chip mono chip-on">24 GDN ON</span><span class="chip mono chip-on">5 Attn ON</span><span class="chip mono chip-off">L19 OFF</span></div>
          <div><span class="output-val mono">739.<span class="output-note">(cut off halfway)</span></span></div>
          <div style="text-align:center;"><span class="badge badge-fail">FAIL</span></div>
          <div class="proves">Layer 19 acts as the main exact-lookup bridge.</div>
        </div>
      </div>
      <div class="takeaway" style="margin-top:22px;">
        <strong>Bottom line:</strong> The 24 GDN layers carry the general flow and vibe of the text, while the 6 Full-Attention layers&mdash;especially Layer 19&mdash;work like a Ctrl+F search bar for exact facts.
      </div>
    </div></body></html>"""
    render_png("03_pin_memory_test", html, 1360, 805)


def chart_04_attention_layers():
    sweep_cards = []
    for s in HYBRID["context_sweep"]:
        k_lbl = f"{s['context_tokens']//1024}K"
        sec = s["prefill_ms"] / 1000.0
        badge = '<span class="badge badge-pass">PASS &middot; 739418</span>' if s["hit"] else '<span class="badge badge-fail">FAIL</span>'
        sweep_cards.append(f"""
        <div class="sw-card">
          <div class="sw-top"><span class="sw-k">{k_lbl}</span><span class="sw-sec mono">{sec:.1f}s prefill</span></div>
          <div>{badge}</div>
        </div>""")

    abl_map = {d["condition"]: d for d in HYBRID["ablations"]["4096"]}
    layers = [4, 9, 14, 19, 24, 29]
    layer_cards = []
    for L in layers:
        rec = abl_map[f"ablate_attn_L{L}"]
        hit = rec["hit"]
        out = rec["generated_text"].replace("\n", " ").strip()
        if len(out) > 40:
            out = out[:37] + "..."
        cls = "layer-card" if hit else "layer-card fail"
        badge = '<span class="badge badge-pass">PASS</span>' if hit else '<span class="badge badge-fail">FAIL</span>'
        role = "Survives without this layer" if hit else "Halted mid-PIN &mdash; critical hub"
        layer_cards.append(f"""
        <div class="{cls}">
          <div class="lc-head">
            <span class="lc-name">Layer {L} <span class="lc-sub">Zeroed</span></span>
            {badge}
          </div>
          <div class="lc-out mono">"{out}"</div>
          <div class="lc-role">{role}</div>
        </div>""")

    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      {BASE_CSS}
      .canvas {{ width: 1280px; }}
      .sweep-grid {{
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 12px;
        margin-bottom: 24px;
      }}
      .sw-card {{
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 13px 15px;
        background: #FFFFFF;
      }}
      .sw-top {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 8px;
      }}
      .sw-k {{ font-size: 18px; font-weight: 700; color: #111827; }}
      .sw-sec {{ font-size: 12px; color: #6B7280; }}
      .layer-grid {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
      }}
      .layer-card {{
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 15px 17px;
        background: #FFFFFF;
      }}
      .layer-card.fail {{
        background: #FEF2F2;
        border-color: #FECACA;
      }}
      .lc-head {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
      }}
      .lc-name {{ font-size: 15px; font-weight: 700; color: #111827; }}
      .lc-sub {{ font-size: 12px; font-weight: 500; color: #6B7280; margin-left: 4px; }}
      .lc-out {{
        font-size: 12.5px;
        color: #334155;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 7px 9px;
        margin-bottom: 8px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }}
      .layer-card.fail .lc-out {{
        background: #FFFFFF;
        border-color: #FECACA;
        color: #111827;
        font-weight: 700;
      }}
      .lc-role {{ font-size: 12.5px; color: #6B7280; }}
      .layer-card.fail .lc-role {{ color: #B91C1C; font-weight: 600; }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">OLMICRO-2.7B &middot; CONTEXT SCALING &amp; SINGLE-LAYER ABLATIONS</div>
        <h1 class="title">100% Recall Through 32K &mdash; And Why Attention Layer 19 Matters</h1>
        <p class="subtitle">The unablated model retrieves <span class="mono" style="font-weight:700;color:#111827;">739418</span> every time from 1K to 32K tokens. Knocking out each Full-Attention layer one at a time reveals a single bottleneck.</p>
      </div>
      <div class="section-label">1 &middot; Baseline Prompt Length Sweep (5 / 5 Exact Recall)</div>
      <div class="sweep-grid">{"".join(sweep_cards)}</div>
      <div class="section-label">2 &middot; Zeroing One Full-Attention Layer at a Time (4,096 Tokens)</div>
      <div class="layer-grid">{"".join(layer_cards)}</div>
      <div class="takeaway">
        <strong>What stands out:</strong> 5 out of the 6 attention layers can each be turned off individually without losing a digit. Only <strong>Layer 19</strong> breaks exact lookup in half (<code>"739."</code>).
      </div>
    </div></body></html>"""
    render_png("04_all_attention_layers", html, 1280, 648)


def _ylgnbu_color(t: float) -> str:
    # Smooth 5-stop YlGnBu ramp (0.0 -> pale yellow, 1.0 -> deep navy)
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
    gdn_layers = HYBRID["gdn_decay"]["layers"]
    all_vals = [h for entry in gdn_layers for h in entry["halflife_tokens"]]
    fast_cnt = sum(1 for v in all_vals if v < 10.0)
    med = statistics.median(all_vals)
    mx = max(all_vals)
    vmin = min(all_vals)

    log_min = math.log10(vmin)
    log_max = math.log10(mx)

    cell_w, cell_h = 62, 20
    gap_x, gap_y = 3, 3
    left_m, top_m = 46, 12
    cols = 16
    rows = len(gdn_layers)
    svg_w = left_m + cols * (cell_w + gap_x) + 12
    svg_h = top_m + rows * (cell_h + gap_y) + 28

    svg_parts = []
    for r, entry in enumerate(gdn_layers):
        y = top_m + r * (cell_h + gap_y)
        svg_parts.append(
            f'<text x="{left_m - 10}" y="{y + cell_h/2 + 4:.1f}" text-anchor="end" '
            f'font-size="11.5" font-weight="600" fill="#4B5563" font-family="SF Mono, Menlo, monospace">L{entry["layer"]}</text>'
        )
        for c, val in enumerate(entry["halflife_tokens"]):
            x = left_m + c * (cell_w + gap_x)
            t = (math.log10(val) - log_min) / (log_max - log_min)
            fill = _ylgnbu_color(t)
            svg_parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" rx="3" fill="{fill}" />'
            )
            if val >= 2000:
                lbl = f"{val/1000:.0f}k" if val >= 10000 else f"{val/1000:.1f}k"
                svg_parts.append(
                    f'<text x="{x + cell_w/2:.1f}" y="{y + cell_h/2 + 4:.1f}" text-anchor="middle" '
                    f'font-size="11" font-weight="700" fill="#FFFFFF" font-family="SF Mono, Menlo, monospace">{lbl}</text>'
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
      .stat-grid {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 14px;
        margin-bottom: 18px;
      }}
      .stat-card {{
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 14px 18px;
        background: #F8FAFC;
      }}
      .stat-num {{ font-size: 22px; font-weight: 700; color: #111827; margin-bottom: 3px; }}
      .stat-lbl {{ font-size: 13px; color: #4B5563; line-height: 1.4; }}
      .hm-card {{
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 18px 20px 14px 20px;
      }}
      .legend-bar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-top: 10px;
        padding: 0 46px 0 46px;
        font-size: 12px;
        color: #6B7280;
      }}
      .ramp {{
        flex: 1;
        height: 10px;
        margin: 0 14px;
        border-radius: 999px;
        background: linear-gradient(90deg, rgb(255,255,217) 0%, rgb(199,233,180) 25%, rgb(65,182,196) 50%, rgb(34,94,168) 75%, rgb(8,29,88) 100%);
        border: 1px solid #E5E7EB;
      }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">OLMICRO-2.7B &middot; INSIDE ALL 384 GDN SCRATCHPAD HEADS (24 LAYERS &times; 16 HEADS)</div>
        <h1 class="title">How Fast Each GDN Scratchpad Head Forgets</h1>
        <p class="subtitle">Half-life in tokens (how far text can advance before a head's memory fades by 50%), measured across a 512-token prompt.</p>
      </div>
      <div class="stat-grid">
        <div class="stat-card">
          <div class="stat-num mono">{fast_cnt} / 384 heads</div>
          <div class="stat-lbl"><strong>Fast Resetters (&lt;10 tok):</strong> Wipe almost immediately to track punctuation and local word flow.</div>
        </div>
        <div class="stat-card">
          <div class="stat-num mono">{med:.1f} tokens</div>
          <div class="stat-lbl"><strong>Typical Phrase Buffer (Median):</strong> Holds the current clause, code line, or variable name.</div>
        </div>
        <div class="stat-card" style="background:#EFF6FF; border-color:#BFDBFE;">
          <div class="stat-num mono" style="color:#1D4ED8;">{mx:,.0f} tokens</div>
          <div class="stat-lbl"><strong>Longest Anchor (L3 &middot; H8):</strong> Barely decays&mdash;acts like a document-long topic register (next: L1 &middot; H2 = 30k).</div>
        </div>
      </div>
      <div class="hm-card">
        <div class="section-label">All 384 Heads &middot; Half-Life Log Scale (Light = Forgets Immediately &rarr; Dark Navy = Preserves Tens of Thousands of Tokens)</div>
        {svg_grid}
        <div class="legend-bar">
          <span class="mono">0.27 tok (instant wipe)</span>
          <div class="ramp"></div>
          <span class="mono">67,108 tok (long-horizon anchor)</span>
        </div>
      </div>
    </div></body></html>"""
    render_png("05_gdn_memory_horizons", html, 1280, 960)


def chart_06_checkpoint_emergence():
    # Build clean SVG chart of Max vs Median GDN Half-Life (log scale) across 7 checkpoints
    n = len(CKPTS)
    svg_w, svg_h = 1140, 255
    pad_l, pad_r, pad_t, pad_b = 76, 48, 28, 42
    plot_w = svg_w - pad_l - pad_r
    plot_h = svg_h - pad_t - pad_b

    y_min_log, y_max_log = math.log10(3.5), math.log10(900000.0)

    def x_at(idx):
        return pad_l + (idx / (n - 1)) * plot_w

    def y_at(val):
        lv = math.log10(val)
        return pad_t + plot_h * (1.0 - (lv - y_min_log) / (y_max_log - y_min_log))

    # Stage bands
    step_dx = plot_w / (n - 1)
    bands = f"""
      <rect x="{pad_l - 22}" y="{pad_t}" width="{4.5 * step_dx + 22}" height="{plot_h}" fill="#F8FAFC" />
      <rect x="{pad_l + 4.5 * step_dx}" y="{pad_t}" width="{1.0 * step_dx}" height="{plot_h}" fill="#FFFBEB" />
      <rect x="{pad_l + 5.5 * step_dx}" y="{pad_t}" width="{0.5 * step_dx + 22}" height="{plot_h}" fill="#ECFDF5" />
      <text x="{pad_l + 2.25 * step_dx}" y="{pad_t + 17}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#64748B">STAGE 1 &middot; PRETRAINING (0 &rarr; 422.5B)</text>
      <text x="{pad_l + 5.0 * step_dx}" y="{pad_t + 17}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#B45309">STAGE 2</text>
      <text x="{pad_l + 5.75 * step_dx + 10}" y="{pad_t + 17}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#059669">STAGE 3 (64K)</text>
    """

    grid_lines = []
    for tick in [10, 100, 1000, 10000, 100000]:
        yy = y_at(tick)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{svg_w - pad_r}" y2="{yy:.1f}" stroke="#E5E7EB" stroke-width="1" />'
            f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#6B7280" font-family="SF Mono, Menlo, monospace">{tick:,}</text>'
        )

    pts_max = [(x_at(i), y_at(c["gdn_halflife_max"]), c["gdn_halflife_max"]) for i, c in enumerate(CKPTS)]
    pts_med = [(x_at(i), y_at(c["gdn_halflife_median"]), c["gdn_halflife_median"]) for i, c in enumerate(CKPTS)]

    poly_max = " ".join(f"{px:.1f},{py:.1f}" for px, py, _ in pts_max)
    poly_med = " ".join(f"{px:.1f},{py:.1f}" for px, py, _ in pts_med)

    marks = [
        f'<polyline points="{poly_max}" fill="none" stroke="#2563EB" stroke-width="2.6" />',
        f'<polyline points="{poly_med}" fill="none" stroke="#0D9488" stroke-width="2.0" stroke-dasharray="5,4" />',
    ]
    x_names = ["Step 0", "5k (13B)", "20k (52B)", "60k (157B)", "S1 (422B)", "S2 (522B)", "S3 (622B)"]
    for i, ((px, py, mv), (_, my, mdv), xnm) in enumerate(zip(pts_max, pts_med, x_names)):
        marks.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.8" fill="#2563EB" stroke="#FFFFFF" stroke-width="1.5" />')
        if i == 0:
            marks.append(f'<text x="{px + 6:.1f}" y="{py - 11:.1f}" text-anchor="start" font-size="11.5" font-weight="700" fill="#1D4ED8" font-family="SF Mono, Menlo, monospace">{mv:,.0f}</text>')
        elif i == n - 1:
            marks.append(f'<text x="{px - 4:.1f}" y="{py - 11:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1D4ED8" font-family="SF Mono, Menlo, monospace">{mv:,.0f}</text>')
        else:
            marks.append(f'<text x="{px:.1f}" y="{py - 11:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1D4ED8" font-family="SF Mono, Menlo, monospace">{mv:,.0f}</text>')
        marks.append(f'<circle cx="{px:.1f}" cy="{my:.1f}" r="4.2" fill="#0D9488" stroke="#FFFFFF" stroke-width="1.5" />')
        marks.append(f'<text x="{px:.1f}" y="{my + 16:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#0F766E" font-family="SF Mono, Menlo, monospace">{mdv:.1f}</text>')
        marks.append(f'<text x="{px:.1f}" y="{svg_h - 10}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#111827">{xnm}</text>')

    svg_chart = f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" style="display:block;">{bands}{"".join(grid_lines)}{"".join(marks)}</svg>'

    milestones = [
        ("Step 0 (Init)", "0 B", "119,342", "Random token soup", "Fail", "712 tok"),
        ("Step 5k", "13.1 B", "20.28", "Loops grammar + Python syntax", "HIT (482915)", "5,350 tok"),
        ("Step 20k", "52.4 B", "19.65", "\"Kingdom of France\"", "HIT (482915)", "3,731 tok"),
        ("Step 60k", "157.3 B", "17.13", "Writes 60 x 2.5 = 120 miles", "HIT (482915)", "3,399 tok"),
        ("S1 Final (Pretrain)", "422.5 B", "14.31", "Knows Paris; gets 2.5 x 60 = 180", "HIT (482915)", "3,561 tok"),
        ("S2 Final (Mid-train)", "522.5 B", "12.99", "Clean exact answer: 150 miles", "HIT (482915)", "4,133 tok"),
        ("S3 Final (64K Ext)", "622.5 B", "12.67", "Exact math + long-context state", "HIT (482915)", "34,076 tok (8.2x)"),
    ]
    rows_html = []
    for idx, (ck, tok_b, ppl, behav, pk, mh) in enumerate(milestones):
        hl = ' style="background:#ECFDF5;"' if idx == 6 else (' style="background:#FFFBEB;"' if idx == 5 else "")
        rows_html.append(f"""
        <tr{hl}>
          <td class="td-b">{ck}</td>
          <td class="mono">{tok_b}</td>
          <td class="mono">{ppl}</td>
          <td>{behav}</td>
          <td class="mono" style="color:{'#059669' if 'HIT' in pk else '#DC2626'}; font-weight:700;">{pk}</td>
          <td class="mono" style="font-weight:700; color:{'#1D4ED8' if idx == 6 else '#111827'};">{mh}</td>
        </tr>""")

    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      {BASE_CSS}
      .canvas {{ width: 1280px; }}
      .chart-card {{
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 18px 22px 14px 22px;
        margin-bottom: 18px;
      }}
      .chart-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
      }}
      .legend {{ display: flex; gap: 18px; font-size: 12px; color: #374151; font-weight: 600; }}
      .lg-item {{ display: flex; align-items: center; gap: 6px; }}
      .lg-swatch {{ width: 16px; height: 3px; display: inline-block; }}
      table {{
        width: 100%;
        border-collapse: collapse;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        overflow: hidden;
        font-size: 13px;
      }}
      th {{
        text-align: left;
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: #6B7280;
        background: #F8FAFC;
        padding: 10px 14px;
        border-bottom: 1px solid #E5E7EB;
      }}
      td {{
        padding: 9.5px 14px;
        border-bottom: 1px solid #F1F5F9;
        color: #374151;
      }}
      tr:last-child td {{ border-bottom: none; }}
      .td-b {{ font-weight: 650; color: #111827; }}
    </style></head><body>
    <div class="canvas">
      <div class="header">
        <div class="eyebrow">OLMICRO-275M &middot; EMERGENCE ARCHAEOLOGY ACROSS 7 TRAINING CHECKPOINTS</div>
        <h1 class="title">When Recall, Arithmetic, and Long Memory Turn On During Training</h1>
        <p class="subtitle">Tracing the exact same prompts, 10K passkey test, perplexity passage, and GDN decay rates from random weights (Step 0) through 622.5B tokens.</p>
      </div>
      <div class="chart-card">
        <div class="chart-top">
          <div class="section-label" style="margin:0;">GDN Memory Half-Life Across Training (Tokens, Log Scale)</div>
          <div class="legend">
            <div class="lg-item"><span class="lg-swatch" style="background:#2563EB;"></span>Max Head Half-Life</div>
            <div class="lg-item"><span class="lg-swatch" style="border-top:2.5px dashed #0D9488;"></span>Median Head (~11 tok)</div>
          </div>
        </div>
        {svg_chart}
      </div>
      <table>
        <thead>
          <tr><th>Checkpoint</th><th>Tokens Seen</th><th>WikiText PPL</th><th>What Clicked</th><th>10K Passkey (on 8K Base)</th><th>Max GDN Half-Life</th></tr>
        </thead>
        <tbody>{"".join(rows_html)}</tbody>
      </table>
    </div></body></html>"""
    render_png("06_checkpoint_emergence", html, 1280, 795)


if __name__ == "__main__":
    chart_01_vulkan_speedup()
    chart_02_gpu_breakdown()
    chart_03_pin_memory_test()
    chart_04_attention_layers()
    chart_05_gdn_horizons()
    chart_06_checkpoint_emergence()
