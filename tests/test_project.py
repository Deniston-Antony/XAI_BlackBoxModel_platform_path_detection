"""Checks that the building blocks do what the README says.   Run:  python -m pytest"""
import numpy as np
import pytest
import torch

import config as cfg
from common import SidewalkScore, load_labels, load_model, load_photo, make_superpixels, run_model, to_input
from step4_explain_shap import ESTIMATORS, explain
from step5_test_explanations import AREAS, masks_along
from step6_surface_or_context import credit_by_object, credit_by_place

needs_data = pytest.mark.skipif(not cfg.DATA.exists(), reason="run step1_download_data.py first")


# ---------- SHAP on small games whose Shapley values are known by hand ----------

class Game:
    """Stands in for SidewalkScore: a formula instead of a neural network."""

    def __init__(self, n_superpixels, formula):
        self.n_superpixels, self.formula = n_superpixels, formula

    def __call__(self, masks):
        return self.formula(np.asarray(masks))


@pytest.mark.parametrize("estimator", ESTIMATORS.values(), ids=ESTIMATORS)
def test_shap_shares_teamwork_equally(estimator):
    # Player 0 brings 3. Players 1 and 2 bring 2 only together, so each earns 1. Player 3 costs 1.
    game = Game(8, lambda z: 3 * z[:, 0] + 2 * z[:, 1] * z[:, 2] - z[:, 3])
    np.testing.assert_allclose(estimator(game, 1000, 0), [3, 1, 1, -1, 0, 0, 0, 0], atol=1e-6)


@pytest.mark.parametrize("estimator", ESTIMATORS.values(), ids=ESTIMATORS)
def test_shap_keeps_every_superpixel(estimator):
    # With Kernel SHAP's default setting only 10 of these 60 values would survive.
    worth = np.arange(1, 61) / 60
    np.testing.assert_allclose(estimator(Game(60, lambda z: z @ worth), 1000, 0), worth, atol=1e-6)


# ---------- helper functions ----------

def test_masks_hide_the_right_patches():
    sizes = np.array([0.1, 0.2, 0.3, 0.4])
    order = np.array([1, 0, 2, 3])  # hide patch 1 first, then 0, ...
    hidden = masks_along(order, sizes, hide=True)
    shown = masks_along(order, sizes, hide=False)
    at_30_percent = int(np.abs(AREAS - 0.3).argmin())
    assert hidden[at_30_percent].tolist() == [0, 0, 1, 1]
    assert (hidden[0] == 1).all() and (hidden[-1] == 0).all()
    np.testing.assert_array_equal(shown, 1 - hidden)


def test_credit_is_split_by_pixels():
    superpixels = np.array([[0, 0, 1, 1]])
    labels = np.array([[cfg.SIDEWALK, cfg.ROAD, cfg.ROAD, cfg.ROAD]])
    table = credit_by_object(labels, superpixels, np.array([0.4, 0.1])).set_index("object")["credit"]
    assert table["Sidewalk"] == pytest.approx(0.2)
    assert table["Road"] == pytest.approx(0.3)
    assert table.sum() == pytest.approx(0.5)


def test_credit_is_split_by_place():
    superpixels = np.array([[0, 0, 1, 1, 1, 2]])
    region = np.array([[True, True, True, False, False, False]])  # patch 1 is one third sidewalk
    table = credit_by_place(region, superpixels, np.array([0.5, 0.3, 0.1])).set_index("place")["credit"]
    assert table.to_dict() == pytest.approx({"on it": 0.5, "at its edge": 0.3, "away from it": 0.1})


# ---------- the real model on a real photo ----------

@pytest.fixture(scope="module")
def model():
    return load_model()


@pytest.fixture(scope="module")
def example(model):
    photo = load_photo("ADE_val_00000794")
    superpixels = make_superpixels(photo)
    return photo, superpixels, SidewalkScore(model, photo, superpixels)


@needs_data
def test_class_numbers_match_the_dataset(model):
    lines = (cfg.DATA / "objectInfo150.txt").read_text().splitlines()[1:]
    dataset = {int(line.split("\t")[0]) - 1: line.split("\t")[4].split(",")[0].strip() for line in lines}
    for number, name in {cfg.ROAD: "road", cfg.SIDEWALK: "sidewalk", cfg.PATH: "path"}.items():
        assert dataset[number] == model.config.id2label[number] == name


@needs_data
def test_superpixels(example):
    _, superpixels, _ = example
    assert 50 <= len(np.unique(superpixels)) <= 100
    assert len(np.unique(superpixels)) == superpixels.max() + 1


@needs_data
def test_score_of_the_untouched_photo(model, example):
    photo, _, score = example
    probability = run_model(model, to_input(photo)[None])[0].softmax(dim=0)[cfg.SIDEWALK]
    assert score([np.ones(score.n_superpixels)])[0] == pytest.approx(probability[score.region].mean().item(), abs=1e-3)


@needs_data
def test_region_is_mostly_true_sidewalk(example):
    _, _, score = example
    assert (load_labels("ADE_val_00000794")[score.region_per_pixel()] == cfg.SIDEWALK).mean() > 0.5


@needs_data
@pytest.mark.parametrize("look", ["blur", "mean colour"])
def test_hiding_a_superpixel_changes_only_that_superpixel(model, example, look):
    photo, superpixels, _ = example
    score = SidewalkScore(model, photo, superpixels, look)
    masks = torch.ones(1, score.n_superpixels)
    masks[0, 7] = 0
    changed = (score.masked_photos(masks)[0] != score.photo).any(dim=0).cpu().numpy()
    assert not changed[superpixels != 7].any()
    assert changed[superpixels == 7].mean() > 0.9


@needs_data
def test_shap_values_add_up(example):
    _, _, score = example
    values = explain(score, evaluations=200)
    f_hidden, f_original = score([np.zeros(score.n_superpixels), np.ones(score.n_superpixels)])
    assert values.sum() == pytest.approx(f_original - f_hidden, abs=1e-3)
