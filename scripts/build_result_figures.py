#!/usr/bin/env python3
"""
Build editorial-style result charts for the chemiker presentation.

Numbers are the actual overnight v2 run (2026-06-17):
  Stage 1 : 14-round streaming pre-training on PubChem (121M), val-loss curve.
  Stage 2 : RL non-toxicity (skin + carcinogenicity, DoA-soft) before/after.
  Stage 3 : RAG homing onto high-UV reference, inheriting Stage-2 constraints.

Outputs -> presentations/figures/{fig_stage1_loss,fig_stage2,fig_stage3}.png
Palette matches chemiker_alpha.tex (teal #14B2A6, blue #3B5BD0, muted grey, ink).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ---- palette (mirrors the Beamer deck) --------------------------------------
INK    = "#1A1C20"
BODY   = "#30343B"
MUTED  = "#9097A1"
TEAL   = "#14B2A6"
BLUE   = "#3B5BD0"
PANEL  = "#F1F4F8"
GREY_B = "#C7CDD6"   # "before" bars

# Prefer a Fira-ish / clean sans if available, else fall back gracefully.
for cand in ("Fira Sans", "FiraSans", "Helvetica Neue", "Arial", "DejaVu Sans"):
    if any(cand in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = cand
        break
plt.rcParams.update({
    "font.size": 12,
    "text.color": BODY, "axes.labelcolor": BODY,
    "xtick.color": BODY, "ytick.color": BODY,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "svg.fonttype": "none",
})

FIG = Path("presentations/figures")
FIG.mkdir(parents=True, exist_ok=True)


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


# ============================================================ Stage 1: loss curve
def stage1_loss():
    rounds = list(range(1, 15))
    val = [0.7336, 0.6957, 0.6801, 0.6691, 0.6633, 0.6551, 0.6502,
           0.6474, 0.6436, 0.6411, 0.6378, 0.6352, 0.6336, 0.6324]

    fig, ax = plt.subplots(figsize=(6.4, 3.5), dpi=200)
    ax.plot(rounds, val, "-", color=TEAL, lw=2.4, zorder=3)
    ax.plot(rounds, val, "o", color=TEAL, ms=6, mfc="white", mew=2.0, zorder=4)
    ax.fill_between(rounds, val, min(val) - 0.01, color=TEAL, alpha=0.07, zorder=1)

    # endpoints annotated
    ax.annotate(f"{val[0]:.3f}", (rounds[0], val[0]),
                textcoords="offset points", xytext=(2, 8),
                color=MUTED, fontsize=11)
    ax.annotate(f"{val[-1]:.3f}", (rounds[-1], val[-1]),
                textcoords="offset points", xytext=(-6, 10),
                color=TEAL, fontsize=12, fontweight="bold", ha="right")

    ax.set_xlabel("streaming round  (250k fresh molecules each, 3 epochs)")
    ax.set_ylabel("validation loss")
    ax.set_xticks(rounds)
    ax.set_xlim(0.5, 14.6)
    ax.set_ylim(0.625, 0.745)
    ax.grid(axis="y", color=PANEL, lw=1.0, zorder=0)
    _clean(ax)
    fig.tight_layout()
    out = FIG / "fig_stage1_loss.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


# ===================================================== generic before/after bars
def beforeafter(metrics, fname, figsize=(6.4, 3.6)):
    """metrics: list of (label, before, after, better)  better in {'up','down'}."""
    labels = [m[0] for m in metrics]
    before = [m[1] for m in metrics]
    after  = [m[2] for m in metrics]
    y = list(range(len(metrics)))[::-1]   # top-to-bottom
    h = 0.34

    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    ax.barh([v + h / 2 for v in y], before, height=h, color=GREY_B,
            label="before", zorder=3)
    ax.barh([v - h / 2 for v in y], after, height=h, color=TEAL,
            label="after", zorder=3)

    xmax = max(max(before), max(after))
    for (lab, b, a, better), yi in zip(metrics, y):
        ax.text(b + xmax * 0.012, yi + h / 2, f"{b:.3f}",
                va="center", ha="left", fontsize=9.5, color=MUTED)
        arrow = r"$\blacktriangle$" if better == "up" else r"$\blacktriangledown$"
        good = (a > b) if better == "up" else (a < b)
        col = TEAL if good else "#C0392B"
        ax.text(a + xmax * 0.012, yi - h / 2, f"{a:.3f} " + arrow,
                va="center", ha="left", fontsize=10, color=col, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, xmax * 1.20)
    ax.set_xticks([])
    _clean(ax)
    ax.spines["bottom"].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=10,
              handlelength=1.0, ncol=2, bbox_to_anchor=(1.0, -0.16))
    fig.tight_layout()
    out = FIG / fname
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def stage2():
    beforeafter([
        ("mean reward",        0.505, 0.624, "up"),
        ("constraints OK",     0.853, 0.960, "up"),
        ("QED (drug-likeness)",0.598, 0.676, "up"),
        ("P(skin reaction)",   0.399, 0.351, "down"),
        ("P(carcinogenicity)", 0.428, 0.379, "down"),
    ], "fig_stage2.png")


def stage3():
    # Stage-3 real-world example: ApisTox bee-safe agrochemicals (RAG + scaffold homing).
    beforeafter([
        ("mean reward",          0.266, 0.565, "up"),
        ("scaffold match",       0.321, 0.747, "up"),
        ("bee-safe similarity",  0.209, 0.255, "up"),
        ("constraints OK",       0.883, 1.000, "up"),
        ("SA (desirability)",    0.610, 0.746, "up"),
    ], "fig_stage3.png")


if __name__ == "__main__":
    stage1_loss()
    stage2()
    stage3()
