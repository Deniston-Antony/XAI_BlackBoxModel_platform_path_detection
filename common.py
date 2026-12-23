"""Building blocks shared by SHAP and LIME, so both explain exactly the same thing.

The whole project rests on one function:

    f(masked photo) -> one number      "how strongly does the model say sidewalk?"
"""
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTPS download; the Xet one can stall

import numpy as np
import torch
from PIL import Image, ImageFilter
from skimage.segmentation import slic
from transformers import SegformerForSemanticSegmentation

import config as cfg

# Colour statistics the model was trained with (from its model card)
MEAN = torch.tensor([0.485, 0.456, 0.406])
STD = torch.tensor([0.229, 0.224, 0.225])


# ---------- the frozen model ----------

def load_model():
    """The pretrained model in evaluation mode. It is never trained or changed."""
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"  # Apple GPU
    else:
        device = "cpu"
    precision = torch.float32 if device == "cpu" else torch.float16  # half precision: faster on GPUs
    model = SegformerForSemanticSegmentation.from_pretrained(cfg.MODEL, revision=cfg.MODEL_VERSION)
    return model.to(device, precision).eval()


@torch.inference_mode()
def run_model(model, inputs):
    """Photos (n, 3, 512, 512) in, class scores (n, 150, 128, 128) out. Forward pass only."""
    return model(inputs.to(model.device, model.dtype)).logits.float()


def segment(model, photo):
    """The model's class number for every pixel of a photo."""
    scores = run_model(model, to_input(photo)[None])
    scores = torch.nn.functional.interpolate(scores, size=photo.shape[:2], mode="bilinear")
    return scores[0].argmax(dim=0).cpu().numpy()


# ---------- photos and human labels ----------

def load_photo(photo_id):
    """The photo as a 512 x 512 RGB array."""
    photo = Image.open(cfg.DATA / "images" / "validation" / f"{photo_id}.jpg").convert("RGB")
    return np.asarray(photo.resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), Image.BILINEAR))


def load_labels(photo_id):
    """The human label of every pixel, using the model's class numbers. -1 means "not labelled".

    The files store 0 = not labelled, 1 = wall, ... 7 = road, 12 = sidewalk,
    while the model counts from 0. Subtracting 1 makes the two match.
    """
    labels = Image.open(cfg.DATA / "annotations" / "validation" / f"{photo_id}.png")
    labels = labels.resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), Image.NEAREST)
    return np.asarray(labels).astype(int) - 1


def to_input(photo):
    """RGB array -> normalised tensor, the same preprocessing as the model card."""
    pixels = torch.from_numpy(photo / 255.0).float()
    return ((pixels - MEAN) / STD).permute(2, 0, 1)


# ---------- features: superpixels that can be hidden ----------

def make_superpixels(photo):
    """Cut the photo into 50-100 patches that follow visible edges, numbered 0, 1, 2, ..."""
    return slic(photo, n_segments=cfg.N_SUPERPIXELS, compactness=20, start_label=0)


def load_superpixels(photo_id):
    """The superpixels saved by step 3."""
    return np.asarray(Image.open(cfg.RESULTS / "superpixels" / f"{photo_id}.png")).astype(int)


def hidden_version(photo, look=cfg.HIDDEN_LOOK):
    """The photo with everything hidden. Hidden superpixels are filled from this picture."""
    if look == "mean colour":
        return np.full_like(photo, photo.mean(axis=(0, 1)).round())
    return np.asarray(Image.fromarray(photo).filter(ImageFilter.GaussianBlur(cfg.BLUR_RADIUS)))


# ---------- f(masked photo) -> one number ----------

class SidewalkScore:
    """f: the mean probability of "sidewalk" over region R.

    Region R is where the model says "sidewalk" on the untouched photo. It stays fixed.

    Input : masks (n, number of superpixels), 1 = visible, 0 = hidden
    Output: n scores between 0 and 1
    """

    def __init__(self, model, photo, superpixels, look=cfg.HIDDEN_LOOK):
        self.model = model
        self.n_superpixels = int(superpixels.max()) + 1
        self.superpixels = torch.from_numpy(superpixels).to(model.device)
        self.photo = to_input(photo).to(model.device)
        self.hidden = to_input(hidden_version(photo, look)).to(model.device)
        self.region = run_model(model, self.photo[None])[0].argmax(dim=0) == cfg.SIDEWALK

    def masked_photos(self, masks):
        """One copy of the photo per mask, with the hidden superpixels replaced."""
        visible = masks.to(self.model.device)[:, self.superpixels][:, None]  # 0 or 1 for every pixel
        return visible * self.photo + (1 - visible) * self.hidden

    def __call__(self, masks):
        masks = torch.as_tensor(np.asarray(masks), dtype=torch.float32)
        scores = []
        for batch in masks.split(cfg.BATCH_SIZE):
            probability = run_model(self.model, self.masked_photos(batch)).softmax(dim=1)[:, cfg.SIDEWALK]
            scores.append(probability[:, self.region].mean(dim=1))
        return torch.cat(scores).cpu().numpy()

    def region_per_pixel(self):
        """Region R on the 512 x 512 photo. The model's own output is 128 x 128."""
        return np.kron(self.region.cpu().numpy(), np.ones((4, 4))) == 1
