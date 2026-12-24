"""Prepare the website's data with the project's own Python code.

Input  : results/*.csv from the project, and the example photos in website/data/photos/
Output : website/data/  - study.json  the results of the study
                        - code.json   the lines of Python shown on the page
                        - photos/     for every example photo, everything the six steps produce
Run    : python website/build_data.py            (after the project itself; about 3 minutes on a GPU)
         python website/build_data.py bus_stop   (only one photo)

To add a photo, save it as website/data/photos/<name>.png with 512 x 512 pixels, and add a line to PHOTOS.

The page shows these results at once. When the browser calculates something itself, it compares
its own numbers with these.
"""
import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt
from transformers import SegformerForSemanticSegmentation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg
from common import SidewalkScore, hidden_version, make_superpixels, run_model, to_input
from step4_explain_shap import explain
from step5_test_explanations import masks_along, patch_orders

DATA = Path(__file__).resolve().parent / "data"
PHOTOS = {  # all from Wikimedia Commons, free to use for everyone
    "parked_cars": ("Parked cars", "Artem Svetlov", "CC0", "File:Sakhalinskaya_street.jpg"),
    "tree_street": ("Tree-lined street", "Fons Heijnsbroek", "CC0",
                    "File:View_on_a_conservatory-building_on_the_corner_of_the_botanical_garden_Amsterdam;"
                    "_high_resolution_image_by_FotoDutch_in_June_2013.jpg"),
    "tram_street": ("Tram street", "Ingolfson", "Public domain", "File:Tram_Tracks_In_Arheilgen_Extended_II.jpg"),
    "kerb_ramp": ("Kerb ramp", "Ezekielf", "CC0",
                  "File:Sidewalk_ramp_to_lowered_curb_and_flat_tactile_paving_in_Colchester_VT.jpg"),
    "bus_stop": ("Bus stop", "Brian Drake", "CC0",
                 "File:Transperth_stop_11207_and_bus_1670_during_the_2021_Burrendah_Boulevarde_works_-_no_shelter.jpg"),
}
MARGINS = range(0, 97, 8)  # pixels around region R


def rounded(numbers, digits=6):
    return np.round(np.asarray(numbers, dtype=float), digits).tolist()


def write(name, content):
    (DATA / name).write_text(json.dumps(content, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


# ---------- example photos ----------

class Recorder:
    """Passes masks on to f and keeps every question and answer, so the page can replay them."""

    def __init__(self, score):
        self.score, self.n_superpixels, self.masks, self.f = score, score.n_superpixels, [], []

    def __call__(self, masks):
        self.masks.append(np.asarray(masks).astype(int))
        self.f.append(self.score(masks))
        return self.f[-1]


def replay_shap(score):
    """SHAP as in step 4, plus the random orders and all the scores behind it."""
    recorder = Recorder(score)
    values = explain(recorder)
    masks, f = np.concatenate(recorder.masks), np.concatenate(recorder.f)
    n, per_order = score.n_superpixels, 2 * score.n_superpixels + 1
    orders = [np.abs(np.diff(run, axis=0)).argmax(axis=1)[:n] for run in masks.reshape(-1, per_order, n)]
    return {"orders": np.array(orders).tolist(), "scores": rounded(f.reshape(-1, per_order)), "values": rounded(values, 8)}


def test_curves(score, values, superpixels):
    """Deletion and insertion curves as in step 5."""
    sizes = np.bincount(superpixels.ravel()) / superpixels.size
    orders = patch_orders(values, superpixels, score.region_per_pixel())
    random = np.random.RandomState(cfg.SEED)  # numpy's classic generator, because the browser has it too
    orders["random"] = [random.permutation(len(values)) for _ in range(cfg.N_RANDOM)]
    curves = {}
    for name, key in {"SHAP": "shap", "sidewalk first": "region", "random": "random"}.items():
        curves[key] = {}
        for test, hide in (("deletion", True), ("insertion", False)):
            f = score(np.concatenate([masks_along(order, sizes, hide) for order in orders[name]]))
            curves[key][test] = rounded(f.reshape(len(orders[name]), -1).mean(axis=0))
    return curves


def by_place(model, score, superpixels):
    """f for all 8 ways to show or hide three groups of patches: on region R, at its edge, away from it."""
    in_region = np.bincount(superpixels.ravel(), weights=score.region_per_pixel().ravel()) / np.bincount(superpixels.ravel())
    place = np.select([in_region >= 0.5, in_region > 0], [0, 1], 2)
    results = []
    for number in range(8):  # bit 0: on it, bit 1: at its edge, bit 2: away from it
        mask = torch.tensor(((number >> place) & 1)[None], dtype=torch.float32)
        answer = run_model(model, score.masked_photos(mask))[0].argmax(dim=0)[score.region]
        classes, counts = torch.unique(answer, return_counts=True)
        says = sorted(zip(counts.tolist(), classes.tolist()), reverse=True)[:4]
        results.append({"f": rounded(score(mask)[0]), "says": [[c, round(count / len(answer), 4)] for count, c in says]})
    return results


def hide_region(model, photo, region):
    """Step 6: f without region R and a margin around it, and f with only region R visible."""
    distance = distance_transform_edt(~region)
    results = {}
    for look in ("blur", "mean colour"):
        f = {}
        for margin in MARGINS:
            near = distance <= margin
            without, only = SidewalkScore(model, photo, near.astype(int), look)([[1, 0], [0, 1]])
            f[margin] = rounded(without)
            if margin == 0:
                f["only"] = rounded(only)
        results[look] = f
    return results


def sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def prepare_photo(model, name):
    title, author, licence, page = PHOTOS[name]
    save = lambda picture, ending: picture.save(DATA / "photos" / f"{name}_{ending}", optimize=True)
    photo = np.asarray(Image.open(DATA / "photos" / f"{name}.png").convert("RGB"))
    save(Image.fromarray(photo).resize((160, 160), Image.Resampling.LANCZOS), "small.webp")
    superpixels = make_superpixels(photo)
    score = SidewalkScore(model, photo, superpixels)
    f_hidden, f_photo = score([np.zeros(score.n_superpixels), np.ones(score.n_superpixels)])

    probability, classes = run_model(model, to_input(photo)[None])[0].softmax(dim=0).cpu().topk(3, dim=0)
    # The three most likely classes of each cell, saved as a picture with three colour channels
    labels = {"classes": classes, "probabilities": (probability * 255).round()}
    labels = {key: np.ascontiguousarray(np.moveaxis(layers.numpy(), 0, -1).astype(np.uint8)) for key, layers in labels.items()}
    for key, layers in labels.items():
        save(Image.fromarray(layers), f"{key}.png")

    shap_run = replay_shap(score)
    write(f"photos/{name}.json", {
        "f_photo": rounded(f_photo), "f_hidden": rounded(f_hidden), "n_patches": score.n_superpixels,
        "shap": shap_run,
        "curves": test_curves(score, np.array(shap_run["values"]), superpixels),
        "places": by_place(model, score, superpixels),
        "margins": hide_region(model, photo, score.region_per_pixel()),
        "sha256": {"photo": sha256(photo), "blur": sha256(hidden_version(photo, "blur")),
                   "mean colour": sha256(hidden_version(photo, "mean colour")),
                   "patches": sha256(superpixels.astype(np.uint8)),
                   **{key: sha256(layers) for key, layers in labels.items()}},
    })
    credit = sum(shap_run["values"])
    print(f"{title}: {score.n_superpixels} patches, f = {f_photo:.3f}, hidden {f_hidden:.3f}, "
          f"SHAP values add up to {credit:.4f} (expected {f_photo - f_hidden:.4f})", flush=True)


# ---------- the study ----------

def prepare_study():
    table = lambda name: pd.read_csv(cfg.RESULTS / f"{name}.csv")
    photos = table("3_photos").query("split == 'evaluation'").reset_index(drop=True)
    names = photos["photo"].tolist()
    curves, credit = table("5_curves"), table("6_credit_by_object")
    places, hidden, budget = table("6_credit_by_place"), table("6_hide_the_sidewalk"), table("4_budget_check")

    def per_photo(rows, column):  # one list per photo
        return [rows[rows["photo"] == name][column].tolist() for name in names]

    keys = {"SHAP": "shap", "sidewalk first": "region", "random": "random"}
    checked = table("2_all_photos")
    usable = (checked[["true_road", "true_sidewalk", "predicted_sidewalk"]] >= cfg.MIN_AREA).all(axis=1).sum()
    write("study.json", {
        "funnel": [["labelled photos to choose from", 2000], ["show road, sidewalk or path", len(checked)],
                   ["show enough of road and sidewalk", int(usable)],
                   ["drawn at random for the study", cfg.N_PILOT + cfg.N_EVALUATION]],
        "photos": names,
        "f_photo": photos["f_original"].tolist(),
        "confusion": table("2_confusion_matrix").set_index("human_label").to_dict("index"),
        "budget": [{"estimator": e, "copies": int(c), "agreement": rounded(rows["rank_agreement"].mean(), 4)}
                   for (e, c), rows in budget.groupby(["estimator", "masked_copies"])],
        "curves": {key: {test: per_photo(curves[curves["order"] == order], test) for test in ("deletion", "insertion")}
                   for order, key in keys.items()},
        "objects": {name: {"credit": rows["credit"].tolist(), "area": rows["area"].tolist()}
                    for name, rows in credit.groupby("object", sort=False)},
        "places": {name: {"credit": rows["credit"].tolist(), "area": rows["area"].tolist()}
                   for name, rows in places.groupby("place", sort=False)},
        "margins": [{"look": look, "shown": shown, "f": rounded(rows["f"].mean(), 4),
                     "hidden_area": rounded(rows["hidden_area"].mean(), 4)}
                    for (look, shown), rows in hidden.groupby(["hidden_with", "shown"], sort=False)],
    })


# ---------- the Python code shown on the page ----------

CODE = {
    1: [("common.py", "load_photo")],
    2: [("common.py", "to_input"), ("common.py", "run_model"), ("common.py", "segment")],
    3: [("common.py", "make_superpixels"), ("common.py", "hidden_version"), ("common.py", "SidewalkScore")],
    4: [("step4_explain_shap.py", "explain")],
    5: [("step5_test_explanations.py", "masks_along"), ("step5_test_explanations.py", "patch_orders")],
    6: [("step6_surface_or_context.py", "credit_by_object"), ("step6_surface_or_context.py", "hide_the_sidewalk")],
}


def prepare_code():
    result = {}
    for step, parts in CODE.items():
        result[step] = []
        for file, name in parts:
            text = (ROOT / file).read_text(encoding="utf-8")
            node = next(n for n in ast.parse(text).body if getattr(n, "name", None) == name)
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            source = "\n".join(text.splitlines()[first - 1:node.end_lineno])
            result[step].append({"file": file, "line": first, "end": node.end_lineno, "source": source})
    write("code.json", result)


def main():
    prepare_study()
    prepare_code()
    write("photos.json", [{"id": name, "title": title, "author": author, "licence": licence,
                           "source": "https://commons.wikimedia.org/wiki/" + page}
                          for name, (title, author, licence, page) in PHOTOS.items()])
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    # Full 32-bit precision on every device, because the browser calculates with it too
    model = SegformerForSemanticSegmentation.from_pretrained(cfg.MODEL, revision=cfg.MODEL_VERSION).to(device).eval()
    for name in sys.argv[1:] or PHOTOS:
        prepare_photo(model, name)


if __name__ == "__main__":
    main()
