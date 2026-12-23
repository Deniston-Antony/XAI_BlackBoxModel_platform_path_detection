"""Step 3 - One number and 50-100 features.

Goal   : turn "150 classes for every pixel" into something SHAP can explain.
Input  : the photo list from step 2.
How    : pick photos at random, cut each into superpixels, and measure the score f
         with everything visible and with everything hidden.
Output : results/3_photos.csv and results/superpixels/ (LIME should use the same files)
"""
import numpy as np
import pandas as pd
from PIL import Image

import config as cfg
from common import SidewalkScore, load_model, load_photo, make_superpixels


def choose_photos():
    """Random photos with enough road, enough sidewalk, and a region R to explain."""
    photos = pd.read_csv(cfg.RESULTS / "2_all_photos.csv", dtype={"photo": str})
    areas = photos[["true_road", "true_sidewalk", "predicted_sidewalk"]]
    usable = photos[(areas >= cfg.MIN_AREA).all(axis=1)]
    chosen = usable.sample(cfg.N_PILOT + cfg.N_EVALUATION, random_state=cfg.SEED)
    chosen["split"] = ["pilot"] * cfg.N_PILOT + ["evaluation"] * cfg.N_EVALUATION
    print(f"{len(usable)} of {len(photos)} photos qualify; "
          f"{cfg.N_PILOT} go to the pilot and {cfg.N_EVALUATION} to the evaluation")
    return chosen[["photo", "split"]].reset_index(drop=True)


def main():
    model = load_model()
    photos = choose_photos()
    folder = cfg.RESULTS / "superpixels"
    folder.mkdir(parents=True, exist_ok=True)

    for row, photo_id in photos["photo"].items():
        photo = load_photo(photo_id)
        superpixels = make_superpixels(photo)
        Image.fromarray(superpixels.astype(np.uint8)).save(folder / f"{photo_id}.png")

        score = SidewalkScore(model, photo, superpixels)
        nothing_and_everything = [np.zeros(score.n_superpixels), np.ones(score.n_superpixels)]
        f_hidden, f_original = score(nothing_and_everything)
        photos.loc[row, "superpixels"] = score.n_superpixels
        photos.loc[row, "region_share"] = score.region.float().mean().item()
        photos.loc[row, "f_original"] = f_original
        photos.loc[row, "f_hidden"] = f_hidden

    photos["superpixels"] = photos["superpixels"].astype(int)
    photos.to_csv(cfg.RESULTS / "3_photos.csv", index=False, float_format="%.4f")
    print(f"Superpixels per photo:  {photos['superpixels'].min()} to {photos['superpixels'].max()}")
    print(f"Mean score f, original: {photos['f_original'].mean():.2f}")
    print(f"Mean score f, hidden:   {photos['f_hidden'].mean():.2f}")


if __name__ == "__main__":
    main()
