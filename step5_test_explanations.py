"""Step 5 - Test the explanations.

Goal   : do the highlighted patches really matter, or does the heatmap only look convincing?
Input  : the SHAP values of the 30 evaluation photos.
How    : hide the patches SHAP ranks highest and see how far the score falls. Compare with
         hiding the same area (a) at random and (b) on the sidewalk itself, the obvious guess.
Output : results/5_curves.csv, results/5_score_drops.csv,
         figures/5_deletion_insertion.png, figures/5_score_drops.png
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import config as cfg
from common import SidewalkScore, load_model, load_photo, load_superpixels
from plots import DARK_GREY, GREY, ORANGE, plt, save

AREAS = np.linspace(0, 1, 21)  # 0%, 5%, ... 100% of the photo
AT_HIDDEN_AREA = int(np.abs(AREAS - cfg.HIDDEN_AREA).argmin())
STYLES = {"SHAP": ORANGE, "sidewalk first": DARK_GREY, "random": GREY}


def masks_along(order, sizes, hide):
    """One mask per entry of AREAS: the first patches in `order` are hidden (or shown) up to that area."""
    covered = np.concatenate([[0], np.cumsum(sizes[order])])  # area after 0, 1, 2, ... patches
    masks = np.full((len(AREAS), len(order)), 1.0 if hide else 0.0)
    for mask, area in zip(masks, AREAS):
        n_patches = np.abs(covered - area).argmin()  # as close as whole patches allow
        mask[order[:n_patches]] = 0.0 if hide else 1.0
    return masks


def patch_orders(values, superpixels, region):
    """The three orders to compare. Each entry is a list of orders; random has many."""
    in_region = np.bincount(superpixels.ravel(), weights=region.ravel()) / np.bincount(superpixels.ravel())
    random = np.random.default_rng(cfg.SEED)
    return {
        "SHAP": [np.argsort(-values)],
        "sidewalk first": [np.argsort(-in_region, kind="stable")],
        "random": [random.permutation(len(values)) for _ in range(cfg.N_RANDOM)],
    }


def curves_of_one_photo(score, values, superpixels):
    """Deletion and insertion curves for each order; random orders are averaged."""
    sizes = np.bincount(superpixels.ravel()) / superpixels.size
    tables = []
    for name, orders in patch_orders(values, superpixels, score.region_per_pixel()).items():
        curves = {}
        for test, hide in (("deletion", True), ("insertion", False)):
            masks = np.concatenate([masks_along(order, sizes, hide) for order in orders])
            curves[test] = score(masks).reshape(len(orders), len(AREAS)).mean(axis=0)
            if hide:
                curves["hidden_area"] = ((1 - masks) @ sizes).reshape(len(orders), -1).mean(axis=0)
        tables.append(pd.DataFrame({"order": name, "area": AREAS, **curves}))
    return pd.concat(tables)


def draw_curves(curves):
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    titles = {"deletion": "Deletion: hide the top patches first\n(lower is better)",
              "insertion": "Insertion: reveal the top patches first\n(higher is better)"}
    for axis, (test, title) in zip(axes, titles.items()):
        for name, colour in STYLES.items():
            photos = curves[curves["order"] == name].pivot(index="photo", columns="area", values=test)
            mean, margin = photos.mean(), 1.96 * photos.sem()
            axis.plot(AREAS, mean, color=colour, label=name)
            axis.fill_between(AREAS, mean - margin, mean + margin, color=colour, alpha=0.1, linewidth=0)
        axis.set_title(title)
        axis.set_xlabel("Share of the photo " + ("hidden" if test == "deletion" else "visible"))
        axis.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
        axis.set(xlim=(0, 1), ylim=(0, None))
        axis.grid(axis="y")
    axes[0].set_ylabel("Sidewalk score f")
    axes[0].legend(title="Order of patches", alignment="left")
    save(figure, "5_deletion_insertion.png")


def draw_score_drops(drops):
    drops = drops.sort_values("SHAP").reset_index(drop=True)
    figure, axis = plt.subplots(figsize=(6.4, 5.4), layout="constrained")
    axis.hlines(drops.index, drops["random"], drops["SHAP"], color="#c2c2c2", linewidth=1.5, zorder=1)
    for name in ("random", "SHAP"):
        axis.scatter(drops[name], drops.index, s=60, color=STYLES[name], edgecolor="white", label=name, zorder=2)
    axis.set(yticks=[], ylabel="One row per photo", xlabel="Drop in the sidewalk score f",
             title=f"Hiding {cfg.HIDDEN_AREA:.0%} of the photo: SHAP's patches vs random ones")
    axis.grid(axis="x")
    axis.legend(loc="lower right")
    save(figure, "5_score_drops.png")


def area_under(curves, test):
    """The area under each photo's curve: one row per photo, one column per order."""
    curves = curves.groupby(["photo", "order"])[["area", test]]
    return curves.apply(lambda curve: np.trapezoid(curve[test], curve["area"])).unstack()


def compare(table, other):
    """Paired difference between SHAP and another order, with a 95% bootstrap interval."""
    difference = (table["SHAP"] - table[other]).to_numpy()
    resampled = np.random.default_rng(cfg.SEED).choice(difference, (10_000, len(difference))).mean(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    print(f"  SHAP minus {other}: {difference.mean():+.3f} (95% interval {low:+.3f} to {high:+.3f}), "
          f"SHAP higher in {np.sum(difference > 0)} of {len(difference)} photos, "
          f"Wilcoxon p = {wilcoxon(difference).pvalue:.1g}")


def main():
    model = load_model()
    photos = pd.read_csv(cfg.RESULTS / "3_photos.csv").query("split == 'evaluation'")["photo"]
    shap_values = pd.read_csv(cfg.RESULTS / "4_shap_values.csv")

    tables = []
    for number, photo_id in enumerate(photos, start=1):
        superpixels = load_superpixels(photo_id)
        values = shap_values.query("photo == @photo_id")["value"].to_numpy()
        score = SidewalkScore(model, load_photo(photo_id), superpixels)
        tables.append(curves_of_one_photo(score, values, superpixels).assign(photo=photo_id))
        print(f"  {number}/{len(photos)} {photo_id}", flush=True)
    curves = pd.concat(tables)[["photo", "order", "area", "hidden_area", "deletion", "insertion"]]
    curves.to_csv(cfg.RESULTS / "5_curves.csv", index=False, float_format="%.4f")
    draw_curves(curves)

    untouched = curves[curves["area"] == 0].pivot(index="photo", columns="order", values="deletion")
    partly_hidden = curves[curves["area"] == AREAS[AT_HIDDEN_AREA]]
    drops = untouched - partly_hidden.pivot(index="photo", columns="order", values="deletion")
    drops.reset_index().to_csv(cfg.RESULTS / "5_score_drops.csv", index=False, float_format="%.4f")
    draw_score_drops(drops)

    insertion, deletion = area_under(curves, "insertion"), area_under(curves, "deletion")
    print(f"\nMean over {len(photos)} photos; the untouched photo scores f = {untouched['SHAP'].mean():.2f}")
    print(pd.DataFrame({
        f"score_drop_at_{cfg.HIDDEN_AREA:.0%}": drops.mean(),
        "area_really_hidden": partly_hidden.groupby("order")["hidden_area"].mean(),
        "area_under_deletion": deletion.mean(),
        "area_under_insertion": insertion.mean(),
    }).loc[list(STYLES)].round(3).to_string())
    print(f"Score drop when {cfg.HIDDEN_AREA:.0%} of the photo is hidden (higher is better)")
    compare(drops, "random")
    compare(drops, "sidewalk first")
    print("Area under the insertion curve (higher is better)")
    compare(insertion, "random")
    compare(insertion, "sidewalk first")


if __name__ == "__main__":
    main()
