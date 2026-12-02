"""Render the two primary readouts from a validated phase-recall summary."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.unicode_minus": False})
ink, blue, rust, gray, grid = "#1e2b35", "#306b94", "#bf7044", "#a8b2b8", "#e5e9ea"


def simplify(ax, total):
    ax.set_xlim(0, total)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=grid, linewidth=0.7)
    ax.tick_params(length=0, pad=6, colors=ink)
    ax.invert_yaxis()
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_timing(data):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"wspace": 1.2})
    fig.subplots_adjust(left=0.23, right=0.95, bottom=0.23, top=0.69)
    fig.text(0.035, 0.91, "When does Olmicro need layer 19 to finish a PIN?", fontsize=21, weight="bold", color=ink)
    fig.text(0.035, 0.82, "Final 2.7B checkpoint   ·   10 PINs at 3 depths   ·   4,096 tokens per unassisted prompt", color="#526672")
    tests = [
        (left, "Full PIN generated", [("Intact", "baseline"), ("Muted during passage", "passage_only"),
         ("Muted from question", "query_answer"), ("Muted from first prediction", "answer_only")]),
        (right, "First 3 digits supplied", [("Intact", "supplied_baseline"),
         ("Muted from question", "supplied_query_answer"), ("Muted from first prediction", "supplied_answer_only"),
         ("Muted from suffix prediction", "supplied_suffix_step")])
    ]
    for ax, title, conditions in tests:
        labels = [a for a, _ in conditions]
        hits = [data["original"][b]["exact"] for _, b in conditions]
        ax.barh(range(len(labels)), hits, height=0.52, color=[ink] + [blue] * (len(hits)-1))
        ax.set_yticks(range(len(labels)), labels, fontsize=9.6)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_title(title, loc="left", pad=12, weight="bold", color=ink, fontsize=12)
        for y, n in enumerate(hits):
            ax.text(n-0.7 if n>=5 else n+0.7, y, str(n), va="center", ha="right" if n>=5 else "left",
                    weight="bold", color="white" if n>=5 else ink)
        simplify(ax, 30)
    fig.text(0.035, 0.075, "Bars count exact leading answers out of 30. Muting suppresses the attention output while preserving its cache writes.", color="#526672", fontsize=10)
    fig.savefig(ROOT / "docs/charts/09_phase_recall.png", dpi=165)
    plt.close(fig)


def plot_swaps(data):
    tests=[("Intact", "baseline"), ("Mute layer 19 output", "L19_mute_output"),
           ("Swap layer 19 values", "L19_suffix_values"),
           ("Swap layer 19 keys", "L19_suffix_keys"), ("Swap keys and values together", "L19_suffix_both"),
           ("Swap layer 14 values", "L14_suffix_values"), ("Swap layer 24 values", "L24_suffix_values")]
    fig, ax = plt.subplots(figsize=(9, 5.1))
    fig.subplots_adjust(left=0.34, right=0.95, top=0.72, bottom=0.22)
    fig.text(0.055,0.91,"Which record supplies the next three digits?",fontsize=19,weight="bold",color=ink)
    fig.text(0.055,0.83,"Both records share the supplied prefix. The question names one record.",color="#526672")
    for y, (_, key) in enumerate(tests):
        s=data["cache"]["all"][key]
        start=0
        for count,col in [(s["target"],blue),(s["foil"],rust),(s["n"]-s["target"]-s["foil"],gray)]:
            ax.barh(y,count,left=start,height=0.53,color=col)
            if count:
                ax.text(start+count/2,y,str(count),color="white" if col!=gray else ink,
                        ha="center",va="center",weight="bold",fontsize=10)
            start+=count
    ax.set_yticks(range(len(tests)),[a for a,_ in tests],fontsize=10)
    ax.set_xticks([0,8,16,24,32])
    simplify(ax,32)
    ax.legend(handles=[Patch(color=c,label=l) for c,l in [(blue,"Requested suffix"),(rust,"Other record’s suffix"),(gray,"Other token")]],
              frameon=False,ncol=3,bbox_to_anchor=(1, -0.12),loc="upper right",fontsize=9)
    fig.text(0.055,0.04,"32 next-token decisions across 8 record pairs, 2 label queries, and 2 placements. Each test starts from the same intact state.",fontsize=8.6,color="#526672")
    fig.savefig(ROOT / "docs/charts/10_pin_cache_swap.png",dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    summary = json.loads((ROOT / "data/phase_recall/summary.json").read_text())
    plot_timing(summary)
    plot_swaps(summary)
