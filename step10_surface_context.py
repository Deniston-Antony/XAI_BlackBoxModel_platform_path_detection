import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as cfg

from common import load_labels, load_superpixels

from step6_surface_or_context import credit_by_object


print("Loading existing explanation results...")

lime = pd.read_csv(
    cfg.RESULTS / "4_lime_values.csv"
)

shap = pd.read_csv(
    cfg.RESULTS / "4_shap_values.csv"
)

photos = pd.read_csv(
    cfg.RESULTS / "3_photos.csv"
)

photos = photos[
    photos["split"] == "evaluation"
]

assert len(photos) == 30

methods = {
    "LIME": lime,
    "SHAP": shap
}

all_results = []

for number, photo_id in enumerate(photos.photo, 1):

    print(f"{number}/30 Processing {photo_id}")

    labels = load_labels(photo_id)
    superpixels = load_superpixels(photo_id)

    n = int(superpixels.max()) + 1

    for method, data in methods.items():

        rows = data[
            data.photo == photo_id
        ].sort_values("superpixel")

        assert np.array_equal(
            rows.superpixel.to_numpy(),
            np.arange(n)
        )

        values = rows.value.to_numpy()

        assert np.isfinite(values).all()

        # Keep supporting contributions
        positive = np.maximum(values, 0)

        total = positive.sum()

        if total <= 0:
            raise ValueError(
                f"No positive values for {photo_id}"
            )

        # Normalise within each image
        normalised = positive / total

        # Use the same semantic object grouping
        # as the original SHAP experiment
        credit = credit_by_object(
            labels,
            superpixels,
            normalised
        )

        assert np.isclose(
            credit["credit"].sum(), 1
        )

        credit["photo"] = photo_id
        credit["method"] = method

        all_results.append(credit)


results = pd.concat(
    all_results,
    ignore_index=True
)

results.to_csv(
    cfg.RESULTS / "10_object_importance.csv",
    index=False
)


# Average contribution across images

summary = results.groupby(
    ["object", "method"]
)["credit"].mean().unstack()

summary["Image area"] = results.groupby(
    "object"
)["area"].mean()

summary = summary.sort_values(
    "LIME",
    ascending=False
)

summary = summary * 100

summary.to_csv(
    cfg.RESULTS / "10_object_summary.csv"
)

print("\n========== OBJECT IMPORTANCE (%) ==========\n")

print(summary.round(2).to_string())


# Sidewalk versus all remaining regions

print("\n========== SURFACE VS CONTEXT ==========\n")

for method in ["LIME", "SHAP"]:

    surface = summary.loc[
        "Sidewalk", method
    ]

    context = 100 - surface

    print(f"\n{method}")
    print(f"Sidewalk: {surface:.2f}%")
    print(f"All other regions: {context:.2f}%")


# Importance relative to image coverage

density = pd.DataFrame(
    index=summary.index
)

for method in ["LIME", "SHAP"]:

    density[method] = (
        summary[method]
        / summary["Image area"].replace(0, np.nan)
    )

print("\n========== RELATIVE IMPORTANCE ==========\n")

print(density.round(3).to_string())

density.to_csv(
    cfg.RESULTS / "10_relative_importance.csv"
)


# Generate visual comparison

fig, ax = plt.subplots(figsize=(12, 7))

x = np.arange(len(summary))

width = 0.25

ax.barh(
    x - width,
    summary["LIME"],
    width,
    label="LIME",
    color="#007F86"
)

ax.barh(
    x,
    summary["SHAP"],
    width,
    label="SHAP",
    color="#E38628"
)

ax.barh(
    x + width,
    summary["Image area"],
    width,
    label="Image area",
    color="#AAB4BF"
)

ax.set_yticks(x)
ax.set_yticklabels(summary.index)

ax.invert_yaxis()

ax.set_xlabel("Mean share (%)")

ax.set_title(
    "Which objects support sidewalk predictions?\n"
    "Positive explanation importance across 30 images",
    fontsize=15,
    fontweight="bold"
)

ax.legend()

ax.grid(
    axis="x",
    alpha=0.25
)

plt.tight_layout()

cfg.FIGURES.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    cfg.FIGURES / "10_surface_context.png",
    dpi=250,
    bbox_inches="tight"
)

plt.close()

print("\nSurface and context analysis completed!")