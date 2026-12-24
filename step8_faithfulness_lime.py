import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as cfg

from common import (
    SidewalkScore,
    load_model,
    load_photo,
    load_superpixels
)

from step5_test_explanations import (
    AREAS,
    masks_along
)


print("Loading SegFormer-B0...")
model = load_model()

photos = pd.read_csv(cfg.RESULTS / "3_photos.csv")
photos = photos[photos["split"] == "evaluation"]

lime = pd.read_csv(cfg.RESULTS / "4_lime_values.csv")

# Reuse the SHAP and baseline curves from the repository
existing = pd.read_csv(cfg.RESULTS / "5_curves.csv")

assert len(photos) == 30
assert cfg.HIDDEN_LOOK == "blur"

all_curves = []

for number, photo_id in enumerate(photos.photo, 1):

    print(f"{number}/30 Processing {photo_id}",
          flush=True)

    photo = load_photo(photo_id)
    superpixels = load_superpixels(photo_id)

    score = SidewalkScore(model, photo, superpixels)

    rows = lime[lime.photo == photo_id]
    rows = rows.sort_values("superpixel")

    assert np.array_equal(
        rows.superpixel.to_numpy(),
        np.arange(score.n_superpixels)
    )

    values = rows.value.to_numpy()

    assert np.isfinite(values).all()

    order = np.argsort(-values)

    sizes = (
        np.bincount(superpixels.ravel())
        / superpixels.size
    )

    # Same masking procedure as SHAP
    deletion_masks = masks_along(
        order, sizes, True
    )

    insertion_masks = masks_along(
        order, sizes, False
    )

    deletion_scores = score(deletion_masks)
    insertion_scores = score(insertion_masks)

    hidden_area = (1 - deletion_masks) @ sizes

    reference = existing[
        (existing.photo == photo_id)
        & (existing.order == "SHAP")
    ].sort_values("area")

    assert len(reference) == len(AREAS)

    if not np.isclose(
        deletion_scores[0],
        reference.deletion.iloc[0],
        atol=0.005
    ):
        raise ValueError(
            f"Original score mismatch for {photo_id}"
        )

    for i, area in enumerate(AREAS):

        all_curves.append({
            "photo": photo_id,
            "order": "LIME",
            "area": area,
            "hidden_area": hidden_area[i],
            "deletion": deletion_scores[i],
            "insertion": insertion_scores[i]
        })


lime_curves = pd.DataFrame(all_curves)

lime_curves.to_csv(
    cfg.RESULTS / "8_lime_curves.csv",
    index=False
)

existing = existing[
    existing.order.isin(
        ["SHAP", "random", "sidewalk first"]
    )
].copy()

combined = pd.concat(
    [existing, lime_curves],
    ignore_index=True
)

combined["area"] = combined["area"].round(4)

combined.to_csv(
    cfg.RESULTS / "8_combined_curves.csv",
    index=False
)


# Calculate evaluation metrics

metrics = []

for (photo_id, method), group in combined.groupby(
    ["photo", "order"]
):

    group = group.sort_values("area")

    assert len(group) == len(AREAS)
    assert np.allclose(group.area.to_numpy(), AREAS)

    x = group.area.to_numpy()
    deletion = group.deletion.to_numpy()
    insertion = group.insertion.to_numpy()

    deletion_auc = np.trapezoid(deletion, x)

    insertion_auc = np.trapezoid(insertion, x)

    index = np.argmin(np.abs(x - 0.10))

    score_drop = deletion[0] - deletion[index]

    metrics.append({
        "photo": photo_id,
        "method": method,
        "deletion_auc": deletion_auc,
        "insertion_auc": insertion_auc,
        "score_drop_10": score_drop,
        "actual_hidden_area":
            group.hidden_area.iloc[index]
    })


metrics = pd.DataFrame(metrics)

assert len(metrics) == 120

metrics.to_csv(
    cfg.RESULTS / "8_faithfulness_metrics.csv",
    index=False
)

summary = metrics.groupby("method")[
    [
        "deletion_auc",
        "insertion_auc",
        "score_drop_10",
        "actual_hidden_area"
    ]
].mean()

summary.to_csv(
    cfg.RESULTS / "8_faithfulness_summary.csv"
)

print("\n========== FINAL RESULTS ==========\n")

print(summary.round(4).to_string())


# Compare LIME and SHAP per image

for metric in [
    "score_drop_10",
    "deletion_auc",
    "insertion_auc"
]:

    table = metrics.pivot(
        index="photo",
        columns="method",
        values=metric
    )

    if metric == "deletion_auc":

        lime_wins = (
            table["LIME"] < table["SHAP"]
        ).sum()

        shap_wins = (
            table["SHAP"] < table["LIME"]
        ).sum()

    else:

        lime_wins = (
            table["LIME"] > table["SHAP"]
        ).sum()

        shap_wins = (
            table["SHAP"] > table["LIME"]
        ).sum()

    print(f"\n{metric}")
    print("LIME wins:", lime_wins)
    print("SHAP wins:", shap_wins)
    print("Ties:", len(table) - lime_wins - shap_wins)


# Generate comparison plots

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

colors = {
    "LIME": "#007F86",
    "SHAP": "#E38628",
    "random": "#909090",
    "sidewalk first": "#243B60"
}

for method, color in colors.items():

    data = combined[combined.order == method]

    mean = data.groupby("area")[
        ["deletion", "insertion"]
    ].mean()

    axes[0].plot(
        mean.index * 100,
        mean.deletion,
        label=method,
        color=color,
        linewidth=2.5
    )

    axes[1].plot(
        mean.index * 100,
        mean.insertion,
        label=method,
        color=color,
        linewidth=2.5
    )


axes[0].set_title("Deletion — lower AUC is better")
axes[0].set_xlabel("Target image area hidden (%)")

axes[1].set_title("Insertion — higher AUC is better")
axes[1].set_xlabel("Target image area revealed (%)")

for axis in axes:

    axis.set_ylabel("Mean sidewalk probability")
    axis.set_xlim(0, 100)
    axis.grid(alpha=0.25)
    axis.legend()

plt.suptitle(
    "Faithfulness evaluation of LIME and SHAP",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

cfg.FIGURES.mkdir(parents=True, exist_ok=True)

plt.savefig(
    cfg.FIGURES / "8_faithfulness_comparison.png",
    dpi=250,
    bbox_inches="tight"
)

plt.close()

print("\nAll results saved successfully!")