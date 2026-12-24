"""Step 4b - LIME explanations for the same sidewalk score used by SHAP.

LIME samples binary superpixel masks, evaluates the model, and fits a weighted
linear model around the untouched image.  The fitted coefficient of each
superpixel is its LIME importance.
"""

import time

import lime.lime_base
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

import config as cfg
from common import SidewalkScore, load_model, load_photo, load_superpixels
from plots import draw_heatmap, plt, save


def sample_masks(n_superpixels, n_samples, seed):
    """Return binary masks.  The first row is the untouched image."""
    rng = np.random.default_rng(seed)
    masks = rng.integers(0, 2, size=(n_samples, n_superpixels), dtype=np.int8)
    masks[0] = 1
    return masks


def explain(score, n_samples=1000, seed=cfg.SEED):
    """Calculate one LIME coefficient per superpixel.

    The model output is the scalar ``SidewalkScore`` rather than a normal
    classifier vector, so we call LimeBase directly instead of using
    LimeImageExplainer's classification wrapper.
    """
    masks = sample_masks(score.n_superpixels, n_samples, seed)
    labels = score(masks).reshape(-1, 1)

    # LIME's usual exponential kernel with cosine distance.  The all-visible
    # mask is the reference point, so nearby masks receive larger weights.
    distances = cdist(masks.astype(float), masks[:1].astype(float), metric="cosine").ravel()
    distances[~np.isfinite(distances)] = 1.0
    kernel_width = 0.25
    kernel = lambda d: np.sqrt(np.exp(-(d ** 2) / kernel_width ** 2))
    lime_base = lime.lime_base.LimeBase(kernel, verbose=False, random_state=seed)
    _, local_exp, _, _ = lime_base.explain_instance_with_data(
        masks, labels, distances, label=0,
        num_features=score.n_superpixels,
        feature_selection="none",
    )
    values = np.zeros(score.n_superpixels, dtype=float)
    for feature, coefficient in local_exp:
        values[feature] = coefficient
    return values


def save_heatmap(photo_id, photo, superpixels, values):
    """Save a LIME heatmap using the same colour scale as the SHAP heatmaps."""
    figure, axis = plt.subplots(figsize=(5.2, 4.2), layout="constrained")
    image = draw_heatmap(axis, photo, superpixels, values)
    axis.set_title("LIME: orange supports, blue opposes")
    axis.axis("off")
    figure.colorbar(image, ax=axis, shrink=0.8, label="LIME coefficient")
    save(figure, f"lime_{photo_id}.png", folder=cfg.RESULTS / "lime_heatmaps")


def main():
    model = load_model()
    photos = pd.read_csv(cfg.RESULTS / "3_photos.csv", dtype={"photo": str})

    # Repeat the pilot explanations to measure LIME's run-to-run stability.
    pilot_rows = []
    for photo_id in photos.query("split == 'pilot'")["photo"]:
        photo = load_photo(photo_id)
        superpixels = load_superpixels(photo_id)
        score = SidewalkScore(model, photo, superpixels)
        for budget in (250, 500, 1000):
            start = time.time()
            first = explain(score, budget, seed=1)
            second = explain(score, budget, seed=2)
            from scipy.stats import spearmanr
            pilot_rows.append({
                "photo": photo_id,
                "masked_copies": budget,
                "rank_agreement": spearmanr(first, second).statistic,
                "seconds_per_explanation": (time.time() - start) / 2,
            })
        print(f"Pilot {photo_id} done", flush=True)
    pd.DataFrame(pilot_rows).to_csv(
        cfg.RESULTS / "4_lime_budget_check.csv", index=False, float_format="%.4f"
    )

    rows = []
    evaluation = photos.query("split == 'evaluation'")["photo"]
    for number, photo_id in enumerate(evaluation, start=1):
        photo = load_photo(photo_id)
        superpixels = load_superpixels(photo_id)
        score = SidewalkScore(model, photo, superpixels)
        values = explain(score, n_samples=1000, seed=cfg.SEED)
        save_heatmap(photo_id, photo, superpixels, values)
        rows.extend({"photo": photo_id, "superpixel": i, "value": value}
                    for i, value in enumerate(values))
        print(f"{number}/{len(evaluation)} {photo_id}", flush=True)

    pd.DataFrame(rows).to_csv(
        cfg.RESULTS / "4_lime_values.csv", index=False, float_format="%.6f"
    )
    print("Saved", cfg.RESULTS / "4_lime_values.csv")


if __name__ == "__main__":
    main()
