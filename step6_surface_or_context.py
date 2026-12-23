"""Step 6 - Surface or context?

Goal   : answer the question of the project. Does the model use the sidewalk itself or its surroundings?
Input  : the SHAP values and the human labels of the 30 evaluation photos.
How    : (a) Add up the SHAP credit that falls on sidewalk, road, cars, people, buildings, ...
         (b) Cross-check without SHAP: hide the whole sidewalk, then also a margin around it, and
             see what score the rest of the photo still gives. Do this with two ways of hiding,
             because a conclusion should not depend on one of them.
Output : results/6_credit_by_object.csv, results/6_credit_by_place.csv, results/6_hide_the_sidewalk.csv,
         figures/6_credit_by_object.png, figures/6_hide_the_sidewalk.png, figures/6_examples.png
"""
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

import config as cfg
from common import SidewalkScore, hidden_version, load_labels, load_model, load_photo, load_superpixels
from plots import GREY, INK, ORANGE, draw_heatmap, plt, save
from step5_test_explanations import AT_HIDDEN_AREA, masks_along

OBJECTS = {  # class numbers from data/ADEChallengeData2016/objectInfo150.txt, minus 1
    "Sidewalk": [11],
    "Road": [6],
    "Buildings": [0, 1, 8, 14, 25, 48, 84],
    "Vehicles": [20, 80, 83, 102, 116, 127],
    "People": [12],
    "Trees and plants": [4, 9, 17, 66, 72],
    "Sky": [2],
}
MARGINS = [0, 16, 32, 64]  # pixels around the sidewalk that are hidden too; the photo is 512 wide


# ---------- (a) where the SHAP credit falls ----------

def credit_by_object(labels, superpixels, values):
    """Spread each SHAP value evenly over its superpixel's pixels, then add up per object."""
    pixel_values = (values / np.bincount(superpixels.ravel()))[superpixels]
    credit = {name: pixel_values[np.isin(labels, classes)].sum() for name, classes in OBJECTS.items()}
    area = {name: np.isin(labels, classes).mean() for name, classes in OBJECTS.items()}
    credit["Everything else"] = values.sum() - sum(credit.values())
    area["Everything else"] = 1 - sum(area.values())
    return pd.DataFrame({"credit": credit, "area": area}).rename_axis("object").reset_index()


def credit_by_place(region, superpixels, values):
    """Add up the SHAP values of patches on region R, at its edge, and away from it."""
    pixels = np.bincount(superpixels.ravel())
    in_region = np.bincount(superpixels.ravel(), weights=region.ravel()) / pixels
    place = np.select([in_region >= 0.5, in_region > 0], ["on it", "at its edge"], "away from it")
    patches = pd.DataFrame({"place": place, "credit": values, "area": pixels / pixels.sum()})
    return patches.groupby("place").sum().reindex(["on it", "at its edge", "away from it"], fill_value=0).reset_index()


def draw_credit(credit):
    table = credit.groupby("object")[["credit", "area"]].mean().sort_values("credit")
    margin = 1.96 * credit.groupby("object")["credit"].sem()[table.index]
    figure, axis = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    axis.barh(table.index, table["credit"], height=0.55, color=ORANGE)
    axis.errorbar(table["credit"], table.index, xerr=margin, fmt="none", ecolor=INK, elinewidth=1)
    axis.set_yticks(range(len(table)), [f"{name} ({area:.0%} of the photo)" for name, area in table["area"].items()])
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.axvline(0, color=GREY, linewidth=1)
    axis.set(xlabel="Contribution to the sidewalk score f (mean of 30 photos, 95% interval)",
             title="Where the SHAP credit falls")
    axis.grid(axis="x")
    save(figure, "6_credit_by_object.png")


# ---------- (b) hide the sidewalk itself ----------

def hide_the_sidewalk(model, photo, region):
    """The score without region R and a margin around it, and the score with only region R visible."""
    distance = distance_transform_edt(~region)  # of every pixel to the nearest sidewalk pixel
    rows = []
    for look in ("blur", "mean colour"):
        for margin in MARGINS:
            near = distance <= margin
            score = SidewalkScore(model, photo, near.astype(int), look)  # two patches: 0 = far, 1 = near
            without_sidewalk, only_sidewalk = score([[1, 0], [0, 1]])
            rows.append({"hidden_with": look, "shown": f"without sidewalk, margin {margin}",
                         "f": without_sidewalk, "hidden_area": near.mean()})
            if margin == 0:
                rows.append({"hidden_with": look, "shown": "only sidewalk",
                             "f": only_sidewalk, "hidden_area": 1 - near.mean()})
    return pd.DataFrame(rows)


def draw_hidden_sidewalk(table, f_original):
    labels = {"without sidewalk, margin 0": "Sidewalk hidden"}
    labels |= {f"without sidewalk, margin {m}": f"... and {m} px around it" for m in MARGINS[1:]}
    labels["only sidewalk"] = "Only the sidewalk visible"
    means = table.groupby(["shown", "hidden_with"])["f"].mean().unstack().loc[list(labels)]
    rows = np.arange(len(means))[::-1]

    figure, axis = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
    axis.axvline(f_original, color="#666666", linewidth=1.5, linestyle=(0, (6, 4)))
    axis.annotate(f"everything visible: {f_original:.2f}", (f_original, rows[0] + 0.55), xytext=(-6, 0),
                  textcoords="offset points", ha="right", va="center", color="#666666")
    for look, colour, shift in (("blur", ORANGE, 0.12), ("mean colour", GREY, -0.12)):
        axis.scatter(means[look], rows + shift, s=70, color=colour, edgecolor="white", label=look, zorder=2)
    for row, (_, both) in zip(rows, means.iterrows()):
        text = " to ".join(sorted({f"{value:.2f}" for value in both}))
        axis.annotate(text, (both.max(), row), xytext=(9, 0), textcoords="offset points", va="center")
    axis.set_yticks(rows, labels.values())
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.set(xlim=(0, 0.85), ylim=(-0.6, len(means) - 0.1), xlabel="Sidewalk score f (mean of 30 photos)",
             title="What does the model need to see?")
    axis.grid(axis="x")
    axis.legend(title="Hidden with", alignment="left", loc="lower right", bbox_to_anchor=(0.86, 0))
    save(figure, "6_hide_the_sidewalk.png")


# ---------- three example photos ----------

def draw_examples(shap_values, regions):
    """The photos where SHAP beats random patches the most, typically, and the least."""
    drops = pd.read_csv(cfg.RESULTS / "5_score_drops.csv").set_index("photo")
    ranking = (drops["SHAP"] - drops["random"]).sort_values(ascending=False).index
    examples = {"Best": ranking[0], "Typical": ranking[len(ranking) // 2], "Worst": ranking[-1]}
    before = pd.read_csv(cfg.RESULTS / "3_photos.csv").set_index("photo")["f_original"]

    figure, axes = plt.subplots(3, 3, figsize=(9.6, 9.8), layout="constrained")
    for row, (name, photo_id) in zip(axes, examples.items()):
        photo, superpixels = load_photo(photo_id), load_superpixels(photo_id)
        values = shap_values.query("photo == @photo_id")["value"].to_numpy()
        sizes = np.bincount(superpixels.ravel()) / superpixels.size
        visible = masks_along(np.argsort(-values), sizes, hide=True)[AT_HIDDEN_AREA][superpixels]
        after = before[photo_id] - drops.loc[photo_id, "SHAP"]
        row[0].imshow(photo)
        row[0].contour(regions[photo_id], levels=[0.5], colors="white", linewidths=1.5)
        row[0].set_title(f"{name}: f = {before[photo_id]:.2f} in the outline")
        draw_heatmap(row[1], photo, superpixels, values)
        row[1].set_title("SHAP: orange supports")
        row[2].imshow(np.where(visible[..., None] == 1, photo, hidden_version(photo)))
        row[2].set_title(f"Top {cfg.HIDDEN_AREA:.0%} hidden: f = {after:.2f}")
    for axis in axes.flat:
        axis.axis("off")
    save(figure, "6_examples.png")


def main():
    model = load_model()
    photos = pd.read_csv(cfg.RESULTS / "3_photos.csv").query("split == 'evaluation'")
    shap_values = pd.read_csv(cfg.RESULTS / "4_shap_values.csv")

    objects, places, hidden, regions = [], [], [], {}
    for photo_id in photos["photo"]:
        photo, superpixels = load_photo(photo_id), load_superpixels(photo_id)
        values = shap_values.query("photo == @photo_id")["value"].to_numpy()
        region = regions[photo_id] = SidewalkScore(model, photo, superpixels).region_per_pixel()
        objects.append(credit_by_object(load_labels(photo_id), superpixels, values).assign(photo=photo_id))
        places.append(credit_by_place(region, superpixels, values).assign(photo=photo_id))
        hidden.append(hide_the_sidewalk(model, photo, region).assign(photo=photo_id))

    objects, places, hidden = pd.concat(objects), pd.concat(places), pd.concat(hidden)
    for name, table in (("credit_by_object", objects), ("credit_by_place", places), ("hide_the_sidewalk", hidden)):
        table.to_csv(cfg.RESULTS / f"6_{name}.csv", index=False, float_format="%.4f")
    draw_credit(objects)
    draw_hidden_sidewalk(hidden, photos["f_original"].mean())
    draw_examples(shap_values, regions)

    for title, table, key in (("on which object", objects, "object"), ("relative to region R", places, "place")):
        means = table.groupby(key)[["credit", "area"]].mean().sort_values("credit", ascending=False)
        means["share_of_credit"] = means["credit"] / means["credit"].sum()
        print(f"\n(a) SHAP credit, {title}\n{means.round(3).to_string()}")
    print(f"\n(b) Sidewalk score f; with everything visible it is {photos['f_original'].mean():.3f}")
    print(hidden.groupby(["shown", "hidden_with"])[["f", "hidden_area"]].mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
