import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from scipy.stats import spearmanr

import config as cfg

from common import (
    load_model,
    load_photo,
    load_labels,
    load_superpixels,
    segment
)

from plots import draw_heatmap


output = cfg.RESULTS / "visual_comparison"
output.mkdir(parents=True, exist_ok=True)

lime = pd.read_csv(cfg.RESULTS / "4_lime_values.csv")
shap = pd.read_csv(cfg.RESULTS / "4_shap_values.csv")

photos = pd.read_csv(cfg.RESULTS / "3_photos.csv")
photos = photos[photos["split"] == "evaluation"]

print("Loading SegFormer...")
model = load_model()


def overlay(photo, labels):

    result = photo.astype(float).copy()

    sidewalk = labels == cfg.SIDEWALK
    road = labels == cfg.ROAD

    result[sidewalk] = (
        0.4 * result[sidewalk]
        + 0.6 * np.array([0, 255, 0])
    )

    result[road] = (
        0.4 * result[road]
        + 0.6 * np.array([255, 0, 0])
    )

    return result.astype(np.uint8)


def get_values(table, photo_id, n):

    rows = table[table.photo == photo_id]
    rows = rows.sort_values("superpixel")

    assert np.array_equal(
        rows.superpixel.to_numpy(),
        np.arange(n)
    )

    return rows.value.to_numpy()


for number, photo_id in enumerate(photos.photo, 1):

    print(f"{number}/30 Processing {photo_id}")

    photo = load_photo(photo_id)
    ground_truth = load_labels(photo_id)
    prediction = segment(model, photo)
    superpixels = load_superpixels(photo_id)

    n = int(superpixels.max()) + 1

    lime_values = get_values(lime, photo_id, n)
    shap_values = get_values(shap, photo_id, n)

    correlation = spearmanr(
        lime_values,
        shap_values
    ).statistic

    k = max(1, round(n * 0.10))

    lime_top = set(np.argsort(-lime_values)[:k])
    shap_top = set(np.argsort(-shap_values)[:k])

    overlap = len(lime_top & shap_top) / k

    fig, axes = plt.subplots(
        1, 5,
        figsize=(22, 5.5)
    )

    axes[0].imshow(photo)
    axes[0].set_title("Original image")

    axes[1].imshow(overlay(photo, ground_truth))
    axes[1].set_title("Ground truth")

    axes[2].imshow(overlay(photo, prediction))
    axes[2].set_title("SegFormer-B0 prediction")

    lime_plot = draw_heatmap(
        axes[3], photo, superpixels, lime_values
    )

    axes[3].set_title("LIME explanation")

    shap_plot = draw_heatmap(
        axes[4], photo, superpixels, shap_values
    )

    axes[4].set_title("SHAP explanation")

    fig.colorbar(
        lime_plot,
        ax=axes[3],
        fraction=0.046,
        pad=0.04
    )

    fig.colorbar(
        shap_plot,
        ax=axes[4],
        fraction=0.046,
        pad=0.04
    )

    for axis in axes:
        axis.axis("off")

    fig.suptitle(
        f"{photo_id}  |  "
        f"Spearman = {correlation:.3f}  |  "
        f"Top 10% overlap = {overlap:.1%}",
        fontsize=16,
        fontweight="bold"
    )

    legend = [
        Patch(color="green", label="Sidewalk"),
        Patch(color="red", label="Road"),
        Patch(color="darkorange", label="Supports"),
        Patch(color="steelblue", label="Opposes")
    ]

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=4,
        frameon=False
    )

    plt.tight_layout(rect=[0, 0.08, 1, 0.93])

    plt.savefig(
        output / f"{photo_id}.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

print("\nAll comparison images saved!")
print(output)