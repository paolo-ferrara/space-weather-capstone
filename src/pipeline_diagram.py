"""
Figure 1: the end-to-end research framework.

A schematic rather than a plot: it names each stage of the study, the artefact
each stage produces, and the research question each artefact serves, so that a
reader can trace any reported number back to the step that generated it.
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz  # noqa: E402
from viz import BLUE, ORANGE, AQUA, INK_SECONDARY, REFERENCE, save  # noqa: E402

# (title, detail lines, colour, research questions served)
STAGES = [
    ("Data acquisition",
     ["NASA/GSFC OMNI2 hourly record, 1996-2025",
      "30 yearly files, public and tokenless"],
     BLUE, ""),
    ("Cleaning and quality control",
     ["fill values mapped to NaN; time-index audit",
      "physical-plausibility screen; causal gap fill",
      "with per-variable missingness indicators"],
     BLUE, ""),
    ("Label construction",
     ["$Y_5,\\ Y_7$: max Kp over $(t,\\ t{+}24\\,\\mathrm{h}]\\ \\geq 5,\\ \\geq 7$",
      "severity: min Dst over the same window"],
     BLUE, "RQ1, RQ2"),
    ("Feature engineering",
     ["coupling functions, lags, trailing statistics",
      "27-day recurrence, calendar, solar context",
      "386 features, all closed at the decision hour"],
     ORANGE, "RQ1, RQ2"),
    ("Causality audit",
     ["truncation-invariance test across 386 features",
      "label-window test; causal-fill test"],
     ORANGE, ""),
    ("Out-of-time modelling",
     ["train 1996-2015 | calibrate 2016-2019 | test 2020-2025",
      "climatology and persistence baselines,",
      "logistic regression, gradient boosting"],
     ORANGE, "RQ1"),
    ("Calibration and skill assessment",
     ["Platt and isotonic maps; reliability and sharpness",
      "Brier skill score; block-bootstrap hypothesis tests",
      "skill decomposed by solar-cycle phase"],
     AQUA, "RQ1, RQ3"),
    ("Cost-weighted decision and advisory",
     ["asymmetric cost matrix; net-benefit sweep",
      "LLM agentic advisory layer",
      "(designed; evaluation pending)"],
     AQUA, "RQ4"),
]

BRACKETS = [("Data preparation", 0, 2, BLUE),
            ("Leakage control", 3, 5, ORANGE),
            ("Decision value", 6, 7, AQUA)]

TITLE_PT, DETAIL_PT = 8.8, 7.4
LINE_U = 0.30          # vertical units per detail line
TITLE_U = 0.42         # vertical units for the title line
PAD_U = 0.20           # padding inside a box
GAP_U = 0.34           # vertical gap between boxes


def main():
    viz.use_report_style()

    heights = [TITLE_U + LINE_U * len(d) + 2 * PAD_U for _, d, _, _ in STAGES]
    total = sum(heights) + GAP_U * (len(STAGES) - 1)

    fig, ax = plt.subplots(figsize=(7.3, 0.62 * total))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, total + 0.5)
    ax.axis("off")

    x0, w = 1.45, 6.5
    tops, bottoms = [], []
    y = total + 0.1
    for (title, detail, colour, rq), h in zip(STAGES, heights):
        top, bot = y, y - h
        ax.add_patch(FancyBboxPatch(
            (x0, bot), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.09",
            linewidth=1.1, edgecolor=colour, facecolor=colour, alpha=0.10))
        ax.text(x0 + 0.22, top - PAD_U - TITLE_U / 2, title, size=TITLE_PT,
                weight="bold", va="center", ha="left", color="#0b0b0b")
        for k, line in enumerate(detail):
            ax.text(x0 + 0.22,
                    top - PAD_U - TITLE_U - LINE_U * (k + 0.5),
                    line, size=DETAIL_PT, va="center", ha="left",
                    color=INK_SECONDARY)
        if rq:
            ax.text(x0 + w + 0.20, (top + bot) / 2, rq, size=7.8, va="center",
                    ha="left", color=colour, weight="bold")
        tops.append(top); bottoms.append(bot)
        y = bot - GAP_U

    for i in range(len(STAGES) - 1):
        ax.add_patch(FancyArrowPatch(
            (x0 + w / 2, bottoms[i]), (x0 + w / 2, tops[i + 1]),
            arrowstyle="-|>", mutation_scale=8, linewidth=0.9,
            color=REFERENCE, shrinkA=1, shrinkB=1))

    for label, i0, i1, colour in BRACKETS:
        top, bot = tops[i0], bottoms[i1]
        bx = x0 - 0.26
        ax.plot([bx, bx], [bot, top], color=colour, lw=1.5)
        ax.plot([bx, bx + 0.13], [top, top], color=colour, lw=1.5)
        ax.plot([bx, bx + 0.13], [bot, bot], color=colour, lw=1.5)
        ax.text(bx - 0.16, (top + bot) / 2, label, size=7.8, rotation=90,
                va="center", ha="center", color=colour, linespacing=1.25)

    ax.text(x0 + w + 0.20, total + 0.28, "Serves", size=7.8, ha="left",
            color=INK_SECONDARY, style="italic")
    save(fig, "images/fig01_pipeline.png")


if __name__ == "__main__":
    main()
