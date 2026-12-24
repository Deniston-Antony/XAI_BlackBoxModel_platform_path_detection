import time
import platform

import numpy as np
import pandas as pd
import torch

import config as cfg

from common import (
    load_model,
    load_photo,
    load_superpixels,
    SidewalkScore
)

from step4_explain_lime import explain as lime_explain
from step4_explain_shap import explain as shap_explain


BUDGET = 1000
REPEATS = 3

print("Loading SegFormer-B0...")

model = load_model()

print("Device:", model.device)
print("Platform:", platform.platform())
print("PyTorch:", torch.__version__)


def synchronise():

    if model.device.type == "mps":
        torch.mps.synchronize()

    elif model.device.type == "cuda":
        torch.cuda.synchronize()


class CountingScore:

    def __init__(self, score):

        self.score = score
        self.n_superpixels = score.n_superpixels
        self.count = 0

    def __call__(self, masks):

        self.count += len(masks)

        return self.score(masks)


photos = pd.read_csv(
    cfg.RESULTS / "3_photos.csv"
)

pilot = photos[
    photos["split"] == "pilot"
]

assert len(pilot) == 5

results = []


# Warm up both explanation methods

print("Warming up GPU and explainers...")

first_id = pilot.photo.iloc[0]

warm_score = SidewalkScore(
    model,
    load_photo(first_id),
    load_superpixels(first_id)
)

lime_explain(
    warm_score,
    n_samples=250,
    seed=42
)

shap_explain(
    warm_score,
    evaluations=250,
    seed=42
)

synchronise()

print("Warm-up completed.")


for index, photo_id in enumerate(pilot.photo):

    print(f"\nProcessing {photo_id}")

    photo = load_photo(photo_id)
    superpixels = load_superpixels(photo_id)

    score = SidewalkScore(
        model,
        photo,
        superpixels
    )

    for repeat in range(REPEATS):

        methods = ["LIME", "SHAP"]

        # Alternate execution order
        if (index + repeat) % 2:
            methods.reverse()

        for method in methods:

            counted = CountingScore(score)

            synchronise()

            start = time.perf_counter()

            if method == "LIME":

                values = lime_explain(
                    counted,
                    n_samples=BUDGET,
                    seed=repeat
                )

            else:

                values = shap_explain(
                    counted,
                    evaluations=BUDGET,
                    seed=repeat
                )

            synchronise()

            elapsed = time.perf_counter() - start

            assert np.isfinite(values).all()
            assert counted.count > 0

            results.append({
                "photo": photo_id,
                "method": method,
                "repeat": repeat + 1,
                "runtime_seconds": elapsed,
                "queries": counted.count,
                "milliseconds_per_query":
                    elapsed * 1000 / counted.count
            })

            print(
                f"{method} | Run {repeat + 1} | "
                f"{elapsed:.3f} seconds | "
                f"{counted.count} queries",
                flush=True
            )


df = pd.DataFrame(results)

df.to_csv(
    cfg.RESULTS / "11_runtime_results.csv",
    index=False
)

summary = df.groupby("method").agg(
    mean_seconds=("runtime_seconds", "mean"),
    median_seconds=("runtime_seconds", "median"),
    std_seconds=("runtime_seconds", "std"),
    mean_queries=("queries", "mean"),
    mean_ms_per_query=(
        "milliseconds_per_query", "mean"
    )
)

summary.to_csv(
    cfg.RESULTS / "11_runtime_summary.csv"
)

print("\n========== RUNTIME COMPARISON ==========\n")

print(summary.round(4).to_string())

lime_time = summary.loc[
    "LIME", "median_seconds"
]

shap_time = summary.loc[
    "SHAP", "median_seconds"
]

print("\nSHAP time / LIME time:",
      round(shap_time / lime_time, 3))

print("\nRuntime benchmark completed!")