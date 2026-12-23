"""Step 2 - Check the model.

Goal   : is the model good enough at road and sidewalk to be worth explaining?
Input  : every validation photo that contains road, sidewalk or path.
How    : let the model label each pixel and compare with the human labels.
Output : results/2_confusion_matrix.csv, results/2_all_photos.csv, figures/2_model_check.png
"""
import numpy as np
import pandas as pd

import config as cfg
from common import load_labels, load_model, load_photo, segment
from plots import INK, plt, save

SURFACES = {"road": cfg.ROAD, "sidewalk": cfg.SIDEWALK, "path": cfg.PATH}


def draw(shares, n_photos):
    figure, axis = plt.subplots(figsize=(5.6, 3.4))
    blues = plt.matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#ffffff", "#0e3d7e"])
    axis.imshow(shares, cmap=blues, vmin=0, vmax=1, aspect="auto")
    for row in range(shares.shape[0]):
        for column in range(shares.shape[1]):
            value = shares.iloc[row, column]
            axis.text(column, row, f"{value:.1%}", ha="center", va="center",
                      color="white" if value > 0.5 else INK)
    axis.set_xticks(range(4), shares.columns)
    axis.set_yticks(range(3), shares.index)
    axis.tick_params(length=0)
    axis.spines[:].set_visible(False)
    axis.set_xlabel("Model says")
    axis.set_ylabel("Human label")
    axis.set_title(f"Where do the true pixels go? ({n_photos} photos)")
    save(figure, "2_model_check.png")


def main():
    model = load_model()
    pixels = np.zeros((3, 4), dtype=int)  # rows: human label; columns: road, sidewalk, path, other
    photos = []
    for file in sorted((cfg.DATA / "annotations" / "validation").glob("*.png")):
        labels = load_labels(file.stem)
        if not np.isin(labels, list(SURFACES.values())).any():
            continue
        prediction = segment(model, load_photo(file.stem))
        for row, true_class in enumerate(SURFACES.values()):
            answers = prediction[labels == true_class]
            counts = [np.sum(answers == surface) for surface in SURFACES.values()]
            pixels[row] += counts + [len(answers) - sum(counts)]
        photos.append({
            "photo": file.stem,
            "true_road": np.mean(labels == cfg.ROAD),
            "true_sidewalk": np.mean(labels == cfg.SIDEWALK),
            "predicted_sidewalk": np.mean(prediction == cfg.SIDEWALK),
        })

    cfg.RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(photos).to_csv(cfg.RESULTS / "2_all_photos.csv", index=False, float_format="%.4f")
    table = pd.DataFrame(pixels, index=list(SURFACES), columns=[*SURFACES, "other"])
    table.to_csv(cfg.RESULTS / "2_confusion_matrix.csv", index_label="human_label")
    shares = table.div(table.sum(axis=1), axis=0)
    draw(shares, len(photos))

    print(f"Photos checked:                      {len(photos)}")
    print(f"Sidewalk recall:                     {shares.loc['sidewalk', 'sidewalk']:.1%}")
    print(f"True sidewalk pixels labelled road:  {shares.loc['sidewalk', 'road']:.1%}")
    print(f"True road pixels labelled sidewalk:  {shares.loc['road', 'sidewalk']:.1%}")


if __name__ == "__main__":
    main()
