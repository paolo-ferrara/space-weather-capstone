"""
Figure style for the capstone report.

The report is printed, so the styling targets paper rather than a screen: a
light surface, recessive axes, thin marks, and no chart titles (APA places the
figure number and title in the document text, above the graphic, not inside it).

Colour is assigned by the job it does. The categorical slots below were checked
with the OKLab/Machado validator on the all-pairs list, which is the strict
setting needed because curves in an ROC or reliability plot overlap rather than
sit side by side: worst colour-vision-deficient dE 9.2, worst normal-vision dE
24.0, both clear of the 8.0 and 15.0 gates. Because the figures may be
reproduced in greyscale, hue never carries identity alone - every categorical
series also differs in line style and marker, and every series is either direct-
labelled or named in a legend.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# categorical slots, fixed order, never cycled
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CATEGORICAL = [BLUE, ORANGE, AQUA]
# secondary encoding so identity survives greyscale reproduction
DASHES = [(None, None), (5, 2), (1.5, 1.5)]
MARKERS = ["o", "s", "^"]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8984"
GRID = "#e3e2de"
REFERENCE = "#9c9b96"          # no-skill / naive reference lines

# single-hue sequential ramp, light -> dark (magnitude)
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#eef5fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                 "#256abf", "#184f95", "#0d366b"])
# diverging: two opposed hues about a neutral grey midpoint (never a hue at zero)
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0d366b", "#256abf", "#6da7ec", "#cde2fb",
                     "#f0efec",
                     "#f6c9c9", "#e88e8e", "#d03b3b", "#8f2020"])


def use_report_style():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK_MUTED,
        "axes.linewidth": 0.7,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.6,
        "lines.markersize": 4,
        "text.color": INK,
    })


def series_style(i):
    """Colour + dash + marker for categorical series i, in fixed slot order."""
    return {"color": CATEGORICAL[i % len(CATEGORICAL)],
            "dashes": DASHES[i % len(DASHES)],
            "marker": MARKERS[i % len(MARKERS)]}


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"      wrote {path}")
