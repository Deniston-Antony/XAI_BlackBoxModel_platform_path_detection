"""Step 4 - SHAP.

Goal   : give every superpixel its fair share of the score.
Input  : the photos and superpixels from step 3.
How    : Permutation SHAP. Start with everything hidden and reveal the superpixels one by one
         in a random order. Each superpixel earns the change in f that it causes. Average over
         6 to 8 random orders, each also played backwards. The budget is fixed: at most
         1000 masked copies per photo.
Pilot  : explain 5 photos twice with different random orders. If the two runs disagree,
         the heatmaps are partly noise. Kernel SHAP, the better-known estimator, is tested too.
Output : results/4_shap_values.csv, results/4_budget_check.csv,
         figures/4_budget_check.png, and one heatmap per photo in results/heatmaps/
"""
import time

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

import config as cfg
from common import SidewalkScore, load_model, load_photo, load_superpixels
from plots import DARK_GREY, ORANGE, draw_heatmap, plt, save

BUDGETS = [250, 500, 1000]  # tried on the pilot photos


def explain(score, evaluations=cfg.SHAP_EVALUATIONS, seed=cfg.SEED):
    """The Shapley value of every superpixel. They add up to f(photo) - f(everything hidden)."""
    all_hidden = np.zeros((1, score.n_superpixels))
    all_visible = np.ones((1, score.n_superpixels))
    explainer = shap.PermutationExplainer(score, shap.maskers.Independent(all_hidden), seed=seed)
    return explainer(all_visible, max_evals=evaluations, silent=True).values[0]


def explain_with_kernel_shap(score, evaluations, seed):
    """The better-known estimator. Used only in the pilot, for comparison."""
    np.random.seed(seed)
    all_hidden = np.zeros((1, score.n_superpixels))
    all_visible = np.ones((1, score.n_superpixels))
    explainer = shap.KernelExplainer(score, all_hidden)
    # l1_reg=False matters: by default Kernel SHAP keeps only the 10 strongest superpixels
    return explainer.shap_values(all_visible, nsamples=evaluations, l1_reg=False, silent=True)[0]


ESTIMATORS = {"Permutation SHAP": explain, "Kernel SHAP": explain_with_kernel_shap}


def check_budget(model, photo_ids):
    """Pilot: explain each photo twice with different random masks. Do the two runs agree?"""
    rows = []
    for photo_id in photo_ids:
        score = SidewalkScore(model, load_photo(photo_id), load_superpixels(photo_id))
        for name, estimator in ESTIMATORS.items():
            for budget in BUDGETS:
                start = time.time()
                first, second = estimator(score, budget, seed=1), estimator(score, budget, seed=2)
                rows.append({
                    "photo": photo_id,
                    "estimator": name,
                    "masked_copies": budget,
                    "rank_agreement": spearmanr(first, second).statistic,
                    "seconds_per_explanation": (time.time() - start) / 2,
                })
        print(f"  {photo_id} done", flush=True)
    return pd.DataFrame(rows)


def draw_budget_check(checks):
    figure, axis = plt.subplots(figsize=(5.8, 3.6), layout="constrained")
    for name, colour, label_offset in (("Permutation SHAP", ORANGE, 9), ("Kernel SHAP", DARK_GREY, -17)):
        mean = checks[checks["estimator"] == name].groupby("masked_copies")["rank_agreement"].mean()
        axis.plot(mean.index, mean, color=colour, marker="o", markersize=8, markeredgecolor="white", label=name)
        for budget, value in mean.items():
            axis.annotate(f"{value:.2f}", (budget, value), xytext=(0, label_offset),
                          textcoords="offset points", ha="center")
    axis.set(xticks=BUDGETS, xlim=(180, 1070), ylim=(0, 1.05), xlabel="Masked copies per photo",
             ylabel="Rank correlation of two runs", title="Do two runs give the same explanation?")
    axis.grid(axis="y")
    axis.legend(loc="lower right")
    save(figure, "4_budget_check.png")


def draw_explanation(photo_id, photo, superpixels, values, score):
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    left.imshow(photo)
    left.contour(score.region_per_pixel(), levels=[0.5], colors="white", linewidths=1.5)
    left.set_title("Region R: the model says sidewalk")
    image = draw_heatmap(right, photo, superpixels, values)
    right.set_title("SHAP: orange supports, blue opposes")
    figure.colorbar(image, ax=[left, right], shrink=0.8, label="SHAP value")
    for axis in (left, right):
        axis.axis("off")
    save(figure, f"{photo_id}.png", folder=cfg.RESULTS / "heatmaps")


def main():
    model = load_model()
    photos = pd.read_csv(cfg.RESULTS / "3_photos.csv")

    print("Pilot: do two runs give the same explanation?")
    checks = check_budget(model, photos.query("split == 'pilot'")["photo"])
    checks.to_csv(cfg.RESULTS / "4_budget_check.csv", index=False, float_format="%.4f")
    draw_budget_check(checks)
    means = checks.groupby(["estimator", "masked_copies"])[["rank_agreement", "seconds_per_explanation"]].mean()
    print(means.round(2).to_string())

    photo_ids = photos.query("split == 'evaluation'")["photo"]
    print(f"Explaining the {len(photo_ids)} evaluation photos")
    rows, largest_gap = [], 0
    for number, photo_id in enumerate(photo_ids, start=1):
        photo, superpixels = load_photo(photo_id), load_superpixels(photo_id)
        score = SidewalkScore(model, photo, superpixels)
        values = explain(score)
        f_hidden, f_original = score([np.zeros(len(values)), np.ones(len(values))])
        largest_gap = max(largest_gap, abs(values.sum() - (f_original - f_hidden)))
        rows += [{"photo": photo_id, "superpixel": i, "value": value} for i, value in enumerate(values)]
        draw_explanation(photo_id, photo, superpixels, values, score)
        print(f"  {number}/{len(photo_ids)} {photo_id}", flush=True)

    pd.DataFrame(rows).to_csv(cfg.RESULTS / "4_shap_values.csv", index=False, float_format="%.6f")
    print(f"Self-check: SHAP values add up to f(photo) - f(everything hidden); largest gap {largest_gap:.5f}")


if __name__ == "__main__":
    main()
