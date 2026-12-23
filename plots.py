"""The look of every figure, in one place."""
import matplotlib

matplotlib.use("Agg")  # draw into files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import config as cfg

# Same colours as the presentation: orange = SHAP and "supports", blue = "opposes"
ORANGE, BLUE = "#f47230", "#257de0"
GREY, DARK_GREY = "#8a8a8a", "#4d4d4d"  # comparison lines
INK, SOFT_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OPPOSES_SUPPORTS = LinearSegmentedColormap.from_list("opposes_supports", [BLUE, "#efefef", ORANGE])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "text.color": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": SOFT_INK,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": SOFT_INK,
    "ytick.color": SOFT_INK,
    "lines.linewidth": 2,
    "legend.frameon": False,
})


def save(figure, name, folder=cfg.FIGURES):
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def draw_heatmap(axis, photo, superpixels, values):
    """Paint every superpixel with its SHAP value over a grey copy of the photo."""
    limit = np.abs(values).max()
    axis.imshow(photo.mean(axis=2), cmap="gray", vmin=0, vmax=255)
    return axis.imshow(values[superpixels], cmap=OPPOSES_SUPPORTS, vmin=-limit, vmax=limit, alpha=0.8)
