# Why does the model say "sidewalk"?

Explaining SegFormer-B0 with SHAP

**[Try it in your browser](https://deniston-antony.github.io/XAI_BlackBoxModel_platform_path_detection/).** The website goes through every step with one photo. You can change the settings and run the real model there. Its code is in [website/](website/), separate from this project.

**Question.** A vehicle or robot must not confuse road and sidewalk. SegFormer-B0 labels every pixel of a street photo. When it says "sidewalk", does it look at the surface itself, or at the surroundings such as cars, people and buildings? We treat the model as a black box (photo in, class scores out) and explain it from the outside with SHAP.

**Answer.** It needs both, together:

- **The surface alone is not enough.** With only the sidewalk visible, the sidewalk score falls from 0.75 to 0.03–0.06.
- **The surroundings alone go surprisingly far.** With the sidewalk hidden, the model still gives 0.30–0.39.
- **The surroundings that matter are close by.** Hide another 32 pixels around the sidewalk (6% of the photo's width) and the score drops to 0.07. Vehicles and people together get only 8% of the SHAP credit.
- **The SHAP heatmaps can be trusted, within limits.** Hiding the 10% of a photo that SHAP ranks highest costs 0.43 points of score. Hiding random patches of the same size costs 0.06. SHAP wins on all 30 photos.

LIME is the other half of this project. It can use the same photos, patches and score, see [Using the same setup for LIME](#using-the-same-setup-for-lime).

## The big picture

```
INPUT                      PROCESS                                    OUTPUT

30 street photos           1. cut each photo into 50-100 patches      a heatmap per photo: which patches
      +              -->   2. hide patches, ask the model again  -->  made the model say "sidewalk"?
frozen SegFormer-B0           (up to 1000 times per photo)            a test: is the heatmap right?
                           3. SHAP shares out the credit              an answer: surface or context?
```

The model gives 150 class scores for every pixel, but SHAP needs a single number. The whole project rests on this one:

> **f(photo with hidden patches) = mean probability of "sidewalk" over region R**
>
> Region R is the area the model calls "sidewalk" in the untouched photo. It stays fixed while patches are hidden.

## Stage by stage

Each stage is one short script. Its first lines state the goal, input, method and output.

| Stage | Goal | How it is done |
|---|---|---|
| 1. [Get the data](step1_download_data.py) | The same data on every computer | Download ADE20K (SceneParse150) and keep its 2,000 labelled validation photos |
| 2. [Check the model](step2_check_model.py) | Is it good enough to be worth explaining? | Compare its labels with human labels on all 520 photos with road, sidewalk or path |
| 3. [Prepare features](step3_prepare_features.py) | Turn "150 classes per pixel" into one number and 50–100 features | Pick 5 pilot and 30 evaluation photos at random from the 148 that show enough road and sidewalk, cut them into superpixels, define f |
| 4. [Explain with SHAP](step4_explain_shap.py) | Give every patch its fair share of the score | Reveal patches one by one in random order and record how much each one changes f |
| 5. [Test the explanations](step5_test_explanations.py) | Do the highlighted patches really matter? | Hide the top patches, and compare with random patches and with the sidewalk itself |
| 6. [Surface or context?](step6_surface_or_context.py) | Answer the question | Add up the SHAP credit per object, then hide the sidewalk itself as a cross-check |

**How SHAP works here.** Think of the patches as players in a team and of f as the team's score. Start with everything hidden and let the players join one by one, in random order. Each player earns the change in score at the moment they join. Averaged over all possible orders, this is the player's Shapley value φ. There are far too many orders to try them all, so SHAP takes a random sample: here 6 to 8 orders per photo, each played forwards and backwards. The values still add up exactly:

> φ₁ + φ₂ + … + φₙ = f(untouched photo) − f(everything hidden)

## Results

### Stage 2: the model is usable, but not perfect

<img src="results/figures/2_model_check.png" width="480" alt="Confusion matrix of road, sidewalk and path">

It finds 71% of the true sidewalk pixels and calls another 15% "road", which could send a vehicle onto the sidewalk. The reverse, true road labelled as sidewalk, affects 7.5% of the road pixels. "Path" is weak at 31%, so we explain "sidewalk".

### Stage 4: a pilot decided how to run SHAP

SHAP estimates its values from random orders, so two runs differ. If they differ a lot, the heatmap is mostly noise. We explained 5 pilot photos twice and compared the two results.

<img src="results/figures/4_budget_check.png" width="480" alt="Agreement of two SHAP runs for two estimators and three budgets">

With the same budget of 1,000 masked copies per photo (one model call each), two runs of the well-known Kernel SHAP agree at a rank correlation of only 0.62. Permutation SHAP reaches 0.84, so we use that. One explanation takes about 12 seconds on an Apple M2 Pro.

### Stage 5: the highlighted patches really matter

<img src="results/figures/5_deletion_insertion.png" width="820" alt="Deletion and insertion curves for SHAP, sidewalk first and random">

| Patches chosen by | Score drop when 10% of the photo is hidden (higher is better) | Area under the insertion curve (higher is better) |
|---|---|---|
| **SHAP** | **0.43** | **0.60** |
| Sidewalk first | 0.38 | 0.46 |
| Random | 0.06 | 0.30 |

- **Against random patches, SHAP wins clearly:** by 0.36 points (95% interval 0.31 to 0.42), on 30 of 30 photos.
- **"Sidewalk first" is the harder test.** It simply hides the sidewalk itself, the guess anyone would make without SHAP. When 10% is hidden, SHAP is not clearly better (0.04 points, 95% interval −0.01 to 0.10).
- **SHAP does add something the obvious guess misses.** When patches are revealed instead, SHAP's order brings the score back faster on 30 of 30 photos, because it also picks the surroundings that the model needs.

<img src="results/figures/5_score_drops.png" width="480" alt="Score drop per photo for SHAP and random patches">

### Stage 6: surface or context?

<img src="results/figures/6_credit_by_object.png" width="600" alt="SHAP credit per object type">

The sidewalk covers 9% of the photos but earns 31% of the credit, more than any other object. Buildings (26%) and road (22%) follow. Vehicles (6%) and people (2%) add little, partly because they are small.

Closeness matters. Patches on the sidewalk earn 31% of the credit and patches at its edge 37%, although together they cover only a quarter of the photo. The other three quarters share the remaining 31%.

To cross-check this without SHAP, we hid the sidewalk itself:

<img src="results/figures/6_hide_the_sidewalk.png" width="600" alt="Sidewalk score when the sidewalk or its surroundings are hidden">

The score falls, but not to zero. It almost disappears only when the strip around the sidewalk is hidden too. This is not simply because more of the photo is hidden: the sidewalk plus 32 pixels is 21% of the photo and leaves a score of 0.07, while hiding a random 20% leaves 0.60.

### Three photos: the best, a typical and the worst case

Chosen by rule, not by hand: the photos where SHAP beats random patches the most, the median, and the least.

<img src="results/figures/6_examples.png" width="760" alt="Three example photos with SHAP heatmaps and the top patches hidden">

In the worst case SHAP highlights trees and a pole. Hiding them hardly changes the score, most likely because so much of the large, clear sidewalk is still visible.

## Run it yourself

Needs Python 3.11 or newer. The code uses an NVIDIA GPU, an Apple GPU or the CPU, whichever it finds. It was tested on a Mac.

```bash
git clone https://github.com/Deniston-Antony/XAI_BlackBoxModel_platform_path_detection.git
cd XAI_BlackBoxModel_platform_path_detection
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py                  # all six stages
python -m pytest                   # checks of the building blocks
```

`run_all.py` downloads 967 MB once, keeps 93 MB, and then takes about 20 minutes on an Apple M2 Pro (about three times as long without its GPU). Once the earlier stages have run, each stage can also be repeated on its own, for example `python step6_surface_or_context.py`. All settings are in [config.py](config.py).

The random seeds and the model version are fixed. A second full run from a fresh clone, on Python 3.14 instead of 3.11, gave identical result files.

The tests check, among other things, that SHAP finds the right answer in small games whose Shapley values are known by hand, that the values add up, and that hiding a patch changes nothing outside that patch.

## Using the same setup for LIME

Both methods can explain exactly the same thing. These files are ready to use:

- `results/3_photos.csv`: the 5 pilot and 30 evaluation photos
- `results/superpixels/`: the patches of each photo
- `SidewalkScore` in [common.py](common.py): the score f

```python
import numpy as np
from common import SidewalkScore, load_model, load_photo, load_superpixels

photo_id = "ADE_val_00000801"
score = SidewalkScore(load_model(), load_photo(photo_id), load_superpixels(photo_id))
masks = np.random.randint(0, 2, size=(1000, score.n_superpixels))  # 1 = visible, 0 = hidden
f = score(masks)                                                   # 1000 scores for LIME's ridge fit
```

If the LIME weights are saved with the columns `photo, superpixel, value`, like `results/4_shap_values.csv`, the two methods can be compared directly with a rank correlation per photo. Keep the noise in mind: even two SHAP runs agree only at 0.84, so a value close to that already means near-full agreement.

## Limits

- **Hidden patches look unnatural.** The model never saw half-blurred photos in training, so part of every effect is its reaction to odd pictures. The exact shares depend on how patches are hidden: the sidewalk earns 31% of the credit when they are blurred and 35% when they are filled with the photo's mean colour. The order of the top three (sidewalk, buildings, road) stays the same. To repeat this, set `HIDDEN_LOOK = "mean colour"` in [config.py](config.py) and run stages 4 to 6 again.
- **SHAP values are estimates.** Large differences between patches are reliable, small ones are not.
- **f only follows "sidewalk".** It does not say which class takes over when the score drops.
- **Only photos where the model finds a sidewalk are explained.** This says nothing about the sidewalks it misses.
- **One small model and 30 photos.** Other models may behave differently.

## Sources and licences

- Model: [nvidia/segformer-b0-finetuned-ade-512-512](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512), for research and evaluation only. Xie et al., *SegFormer*, NeurIPS 2021, [arXiv:2105.15203](https://arxiv.org/abs/2105.15203)
- Data: [ADE20K / SceneParse150](https://ade20k.csail.mit.edu/), for non-commercial research and education. Zhou et al., IJCV 127, 2019, [arXiv:1608.05442](https://arxiv.org/abs/1608.05442). The photos are not part of this repository; three appear in the example figure.
- SHAP: Lundberg and Lee, NIPS 2017, [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)
- LIME: Ribeiro et al., KDD 2016, [arXiv:1602.04938](https://arxiv.org/abs/1602.04938)
