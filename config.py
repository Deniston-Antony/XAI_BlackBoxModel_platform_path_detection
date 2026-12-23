"""Every setting of the project, in one place."""
from pathlib import Path

# Folders
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "ADEChallengeData2016"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

# Dataset: ADE20K SceneParse150, the official zip (no account needed)
DATASET_URL = "https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"

# Model: SegFormer-B0. The exact version is pinned, so results stay the same.
MODEL = "nvidia/segformer-b0-finetuned-ade-512-512"
MODEL_VERSION = "489d5cd81a0b59fab9b7ea758d3548ebe99677da"
IMAGE_SIZE = 512
BATCH_SIZE = 8  # small on purpose: larger batches need several GB of memory

# Class numbers in the model's output
ROAD, SIDEWALK, PATH = 6, 11, 52

# Which photos to explain
N_PILOT = 5        # used only to choose settings and measure the runtime
N_EVALUATION = 30  # used only for the final results
MIN_AREA = 0.02    # road, sidewalk and region R must each cover at least 2% of the photo

# Features: superpixels, and how a hidden one looks
N_SUPERPIXELS = 75  # what we ask for; SLIC returns between 50 and 100
HIDDEN_LOOK = "blur"  # what a hidden superpixel shows: "blur" or "mean colour"
BLUR_RADIUS = 30      # in pixels, about half the width of a superpixel

# SHAP
SHAP_EVALUATIONS = 1000  # masked copies per photo, the same budget as LIME

# Testing the explanations
HIDDEN_AREA = 0.10  # hide the top patches until 10% of the photo is gone
N_RANDOM = 20       # random patch orders per photo, for comparison

SEED = 0
