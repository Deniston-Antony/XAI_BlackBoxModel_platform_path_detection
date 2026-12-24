"""Write tests/reference.json: what the Python libraries answer. test.mjs expects the same from the browser code.

Run: python website/tests/make_reference.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import slic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import hidden_version, to_input


def made_up_photo(width, height):
    """Stripes, blocks and fine texture from a formula, so that JavaScript can draw the same picture."""
    y, x = np.mgrid[:height, :width]
    layers = [(x * (c + 1) * 3 // 4 + y * (3 - c) // 2 + 60 * ((x // 64 + y // 48) % 3)
               + (x * x + y * 7 * (c + 1)) % 23) % 256 for c in range(3)]
    return np.stack(layers, axis=-1).astype(np.uint8)


def sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def shuffled(seed, n):  # three shuffles in a row, as SHAP does
    np.random.seed(seed)
    order = np.arange(n)
    results = []
    for _ in range(3):
        np.random.shuffle(order)
        results.append(order.tolist())
    return results


photo = made_up_photo(512, 512)
y, x = np.mgrid[:512, :512]
region = ((x // 4 - 60) ** 2 + (y // 4 - 80) ** 2 < 300) | ((x // 4 > 100) & (y // 4 > 118))
distance = distance_transform_edt(~region)

reference = {
    "shuffle": {f"{seed},{n}": shuffled(seed, n) for seed, n in ((0, 62), (1, 7), (42, 200), (2**32 - 1, 33))},
    "blur": {r: sha256(Image.fromarray(photo).filter(ImageFilter.GaussianBlur(r))) for r in (1, 2.5, 7, 17, 30, 45, 60)},
    "mean colour": sha256(hidden_version(photo, "mean colour")),
    "resize": {f"{w},{h}": sha256(np.asarray(Image.fromarray(made_up_photo(w, h)).resize((512, 512), Image.BILINEAR)))
               for w, h in ((683, 512), (700, 300), (90, 1000), (1600, 1200), (1080, 1920))},
    "superpixels": {n: sha256(slic(photo, n_segments=n, compactness=20, start_label=0).astype(np.uint8))
                    for n in (10, 40, 75, 100, 200)},
    "input": sha256(to_input(photo).numpy()),
    "distance": {m: int((distance <= m).sum()) for m in (0, 1, 8, 16, 32, 64, 96)},
}
(Path(__file__).parent / "reference.json").write_text(json.dumps(reference, indent=1))
print("saved reference.json")
