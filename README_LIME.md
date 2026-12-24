# Explaining sidewalk predictions with LIME and Permutation SHAP

Run from the repository root with Python 3.12. Install with `python -m pip install -r requirements-lime.txt`. The comparison uses the repository's existing SHAP values, curves, photo split and superpixel maps. Keep the original blur configuration and model revision.

Run `python run_lime.py` to recompute agreement and statistics in memory and compare them with the saved tables. This reads existing results without loading SegFormer. The check covers those two tables only.

Run `python run_lime.py --rebuild` in a fresh working copy containing the LIME scripts from steps 4, 7, 8, 10 and 11 plus this kit. It downloads validation data if absent, reruns LIME, plots and analyses, and benchmarks both methods. This replaces generated results. The legacy step5_compare_lime_shap.py uses another area cutoff and is excluded. The original run_all.py reproduces the SHAP pipeline separately.

## Experiment

For each image we hold the original predicted sidewalk region fixed and explain its mean sidewalk probability. LIME fits weighted ridge regression on binary masks of the same superpixels used by SHAP. The evaluation uses 30 images with sufficient road, sidewalk and predicted sidewalk. Five separate pilot images support stability and timing measurements.

| Metric | LIME | Permutation SHAP |
|---|---:|---:|
| Pilot repeatability at budget 1,000 | 0.8527 | 0.8415 |
| Deletion AUC (lower is better) | 0.0838 | 0.0856 |
| Insertion AUC (higher is better) | 0.5942 | 0.5974 |
| Score drop near 10% hidden | 0.3939 | 0.4257 |
| Median seconds on Apple MPS | 11.97 | 10.80 |
| Mean masked inputs per explanation | 1000 | 917.2 |

Mean Spearman agreement was 0.7969. The highest-ranked 10% of superpixels overlapped by 71.53% on average. Both methods beat random rankings on all three faithfulness metrics. Paired Wilcoxon tests detected no difference between methods after Holm adjustment across 15 tests. This does not establish equivalence. Step 9 rounds paired advantages to four decimals and reports unadjusted percentile intervals for means using 10,000 paired resamples.

![Deletion and insertion](results/figures/8_faithfulness_comparison.png)

Sidewalk occupied 9.02% of image area and received 26.97% of positive LIME attribution and 28.23% of positive SHAP attribution. Each image's positive weights were normalized and spread uniformly within each superpixel. Mixed patches can cross object boundaries. These shares describe attribution under blurring, not causal effects of individual objects. The study excludes complete misses and does not validate navigation safety.

![Positive attribution by category](results/figures/10_surface_context.png)
