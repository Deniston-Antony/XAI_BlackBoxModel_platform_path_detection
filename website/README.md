# The project as a website

**Open it: [deniston-antony.github.io/XAI_BlackBoxModel_platform_path_detection](https://deniston-antony.github.io/XAI_BlackBoxModel_platform_path_detection/)**

The page follows one street photo through all six steps of the project, from the photo to the answer. You can change every setting, hide parts of the photo, use your own photo, and see at each step whether it works.

This folder is separate from the Python project. The project runs without it. The page only shows the project's results and code.

## What you can try

| Step | Change something | See what happens |
|---|---|---|
| 1. Photo | Pick one of five photos, or your own | The numbers behind every pixel |
| 2. Model | Click a class to see it alone | Labels and certainty for every cell |
| 3. Score and patches | Hide patches; `TARGET`, `N_SUPERPIXELS`, `HIDDEN_LOOK`, `BLUR_RADIUS` | The score f, and what the model says now |
| 4. SHAP | Shapley values by hand; `SHAP_EVALUATIONS`, `SEED` | One random order step by step, then the heatmap |
| 5. Test | `HIDDEN_AREA`, `N_RANDOM` | SHAP against random patches and against "sidewalk first" |
| 6. Answer | The hidden margin around the sidewalk | Which objects carry the decision |

Every step ends with checks. They compare what your browser calculates with what Python found, and turn green or red. "Settings" at the top gives you your values as lines for `config.py`. The address of the page contains them too, so you can share a link to exactly what you see.

## How it works without a server

GitHub Pages only delivers files, it cannot run Python. So the calculation is rewritten in JavaScript and runs in the reader's browser:

- **At first** the page shows results that [build_data.py](build_data.py) prepared with the Python project.
- **"Start the live model"** loads the same SegFormer-B0 (22 MB, once) and runs it with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), on the graphics card if possible. From then on everything is calculated live. SHAP with 1,000 masked copies takes about 45 seconds on a MacBook, and a few minutes without a usable graphics card.

There is no framework and no build step. Each part has a twin in Python:

| Browser | Python |
|---|---|
| [config.js](js/config.js) | `config.py` |
| [image.js](js/image.js), [superpixels.js](js/superpixels.js), [model.js](js/model.js) | `common.py`, with Pillow, scikit-image and PyTorch |
| [shap.js](js/shap.js) | `step4_explain_shap.py`, with the `shap` package |
| [evaluate.js](js/evaluate.js) | `step5_test_explanations.py`, `step6_surface_or_context.py` |
| [numpy.js](js/numpy.js) | numpy's random numbers and rounding |
| [project.js](js/project.js) | `run_all.py`: settings, results, and what must be calculated again |

The rest shows the page: [step1.js](js/step1.js) to [step6.js](js/step6.js) (one file per step), [checks.js](js/checks.js), [charts.js](js/charts.js), [draw.js](js/draw.js), [page.js](js/page.js) (start, photos, settings), [ui.js](js/ui.js) (small helpers), and [engine.js](js/engine.js) with [worker.js](js/worker.js) (calculate in the background, so the page never freezes).

## Run it on your computer

From the project folder:

```bash
python3 -m http.server 8000 --directory website
```

Then open <http://localhost:8000>. Opening `index.html` directly does not work, because browsers do not load JavaScript modules from plain files.

**Tests.** They need only [Node.js](https://nodejs.org) and check that the browser code gives the same numbers as numpy, Pillow, scikit-image, SciPy and `shap`:

```bash
node --test website/tests/test.mjs
```

**Publish.** Every push to `main` that changes this folder runs these tests and then publishes the page ([workflow](../.github/workflows/website.yml)).

**After a new run of the project,** update the prepared results (about 3 minutes on a graphics card):

```bash
python website/build_data.py
```

## Photos, model and licences

The ADE20K photos of the study are not on the page, because their terms do not clearly allow republishing. The five example photos come from Wikimedia Commons, squeezed to 512 × 512 pixels:

| Photo | By | Licence |
|---|---|---|
| [Parked cars](https://commons.wikimedia.org/wiki/File:Sakhalinskaya_street.jpg) | Artem Svetlov | CC0 |
| [Tree-lined street](https://commons.wikimedia.org/wiki/File:View_on_a_conservatory-building_on_the_corner_of_the_botanical_garden_Amsterdam;_high_resolution_image_by_FotoDutch_in_June_2013.jpg) | Fons Heijnsbroek | CC0 |
| [Tram street](https://commons.wikimedia.org/wiki/File:Tram_Tracks_In_Arheilgen_Extended_II.jpg) | Ingolfson | Public domain |
| [Kerb ramp](https://commons.wikimedia.org/wiki/File:Sidewalk_ramp_to_lowered_curb_and_flat_tactile_paving_in_Colchester_VT.jpg) | Ezekielf | CC0 |
| [Bus stop](https://commons.wikimedia.org/wiki/File:Transperth_stop_11207_and_bus_1670_during_the_2021_Burrendah_Boulevarde_works_-_no_shelter.jpg) | Brian Drake | CC0 |

- **Model:** [SegFormer-B0](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) by NVIDIA, for research and evaluation only. The page loads the [browser version](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512) from Hugging Face. No copy is stored here.
- **Typeface:** [Overpass](https://github.com/RedHatOfficial/Overpass), [SIL Open Font License](fonts/OFL.txt).
