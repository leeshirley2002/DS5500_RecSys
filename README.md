# Predicting What Shoppers Buy Next: When Does Personalization Pay Off?

DS5500 Capstone, Team 13, Northeastern University: Yixuan Zou, Xiaobai Li, Sonika Puvvada, Bhakti Vipul Pasnani.
Sponsor: Dr. Kylie Bemis.

## What this project does

Online retailers have far more cart activity than purchases. We test whether cart additions, cart removals and product categories help predict a shopper's next purchase better than purchase history alone, and better than a simple best-sellers list. We use six months of the Synerise RecSys 2025 data. Models learn from activity before November 10, 2022. Validation covers November 10–24 and testing covers November 24 to December 8.

Every model ranks the same 101 products for each shopper: the product they actually bought next plus 100 comparison products. We use two candidate sets. The **uniform** set draws comparison products uniformly at random. The **harder** set draws them with weight √(purchase count + 1). The models are popularity, LightFM, purchase-only SASRec, and SASRec variants that add cart events, product categories, or both.

## Main results (test set)

- **Cart activity helps a little, depending on how histories are built.** With a 24-hour gap before each training target, cart-aware SASRec gains 2.2 HitRate@10 points over purchase-only SASRec with uniform candidates (95% interval 1.8 to 2.6), and 0.9 points with harder candidates. Without the gap it gains nothing. No cart-only model beats popularity overall.
- **Categories help most.** Full + category beats popularity by 4.0 HitRate@10 points with uniform candidates and by 8.6 points with harder candidates.
- **Why popularity stays competitive:**
  - Most shoppers have short purchase histories.
  - Only 4.5% of test targets are repeat purchases.
  - Half of the test targets (49.7%) were never bought by anyone before November 10. Of the models we split this way, only Full + category ranks a real share of these in its top 10: 13.7% with uniform candidates, while every other model is below 1%.

See Report 3 (December 11, 2026) for the full analysis and limitations.

## Data

The raw data is not in this repository. The `.gitignore` excludes `data/` and `*.parquet`. Download the Synerise RecSys 2025 files from [https://recsys.synerise.com/](https://recsys.synerise.com/). Column definitions are in the organizers' repository, [https://github.com/Synerise/recsys2025](https://github.com/Synerise/recsys2025).

The pipeline uses `product_buy.parquet`, `add_to_cart.parquet` and `remove_from_cart.parquet`. Category IDs come from `product_properties.parquet`.

## Repository layout

| File | Purpose |
|---|---|
| `DataIngestion_Subsample.ipynb` | Cleaning, de-duplication, and the K ≥ 5 active-user cohort |
| `Step1_SequenceConstruction.ipynb` | Temporal split, targets, histories and item vocabulary. Writes `artifacts/sequences_and_splits.pkl` |
| `Step2_CandidateSampling_PopularityBaseline.ipynb` | Uniform candidate lists and the popularity baseline. Writes `artifacts/shared_evaluation_candidates.pkl` |
| `evaluation_utils.py` | Shared HitRate@10, NDCG@10 and MRR code |
| `Step2b_Popularity_Test_Evaluation.ipynb` | Popularity on the test shoppers |
| `Step3_LightFM_PurchaseOnlyBaseline.ipynb` | LightFM baseline (WARP loss) |
| `Step4_SASRec.ipynb` | Purchase-only and cart-aware SASRec, main setting (24-hour training gap) |
| `Step4_SASRec_no_gap.ipynb` | The same models without the training gap |
| `Step5_HarderCandidateEvaluation.ipynb`, `Step5b_SmoothedPopularitySampling.ipynb` | Harder candidate lists |
| `Step6_HarderCandidateBaselineEvaluation.ipynb` | Popularity and LightFM on the harder lists |
| `Step4_SASRec_smoothed_harder_candidate.ipynb` | SASRec selected and tested on the harder lists |
| `Step4_SASRec_blend.ipynb` | SASRec blended with popularity on the harder lists |
| `DS5500_SASRec_ablations_smoothed_eval.ipynb` | Re-scores the saved Purchase + add, Purchase + remove and Full + category checkpoints on the harder lists (evaluation only) |
| `Step8_RepeatVsNewPurchaseAnalysis.ipynb` | Repeat vs. new purchases (Report Section 4.6) |
| `Step7_UserGroupAnalysis.ipynb` | Seen vs. unseen targets, shopper groups, and every paired bootstrap interval in the report |
| `preliminary_eda.ipynb`, `event_level_eda.ipynb`, `Cart_to_Purchase_EDA.ipynb`, `ItemCategoryEDA.ipynb` | Exploratory analysis |
| `Behavior_Aware_SASRec.ipynb` | Early exploratory run, **not used in the report**: its evaluation histories included events inside the evaluation window (Report Appendix C.2) |
| `artifacts/` | Saved splits, candidate lists, per-shopper results (`*_user_results.csv`, `*_target_ranks.csv`) and Step7 outputs (`analysis_metrics.csv`, `analysis_differences.csv`) |
| `figures/` | Figures written by the notebooks |

## How to reproduce

Run the notebooks from the repository root in this order. This is the same order as Report Appendix B.

1. `DataIngestion_Subsample`: cleaning and the K ≥ 5 cohort.
2. `Step1_SequenceConstruction`: splits, targets, histories and the item vocabulary. Writes `sequences_and_splits.pkl`.
3. `Step2_CandidateSampling_PopularityBaseline`: uniform candidate lists and popularity. Writes `shared_evaluation_candidates.pkl`.
4. `Step2b_Popularity_Test_Evaluation` and `Step3_LightFM_PurchaseOnlyBaseline`.
5. `Step4_SASRec` and `Step4_SASRec_no_gap`.
6. `Step5_HarderCandidateEvaluation`, `Step5b_SmoothedPopularitySampling` and `Step6_HarderCandidateBaselineEvaluation`: the harder candidate lists and the baselines' scores on them.
7. `Step4_SASRec_smoothed_harder_candidate` and `Step4_SASRec_blend`: SASRec on the harder lists.
   - The cart and category variants (Report Section 3.5) use the main Step 4 configuration. `DS5500_SASRec_ablations_smoothed_eval` scores the Purchase + add, Purchase + remove and Full + category checkpoints on the harder lists.
8. `Step8_RepeatVsNewPurchaseAnalysis`: Section 4.6. It also saves the baselines' ranks on the harder lists.
9. `Step7_UserGroupAnalysis`: Sections 4.2 and 4.5 and Appendix C.3.

Every modeling notebook after Step 2 loads the two saved files and scores the same saved candidate lists. Random steps use seed 42.

Step7 needs only `sequences_and_splits.pkl` and the per-shopper result files in `artifacts/`, so its intervals can be recomputed without retraining. A missing file is skipped. To add a model, add one line to `RESULT_FILES` in the notebook.

SASRec uses CUDA when PyTorch can see a GPU, and the CPU otherwise. GPU training is not fully deterministic, so reruns can differ slightly from the reported numbers: about 0.1–0.2 points on test (Report Appendix C.2).

## Requirements

- All notebooks: `pandas`, `numpy`, `matplotlib`, `scikit-learn` and `pyarrow`.
- `Step3_LightFM_PurchaseOnlyBaseline.ipynb`: `scipy` and `lightfm`. On newer Python, install `lightfm-next`, which uses the same `lightfm` import.
- SASRec notebooks: `torch` and `tqdm`.
- Category EDA: `seaborn`.

```bash
python -m pip install lightfm
```

Install LightFM into the same environment as the notebook kernel, then restart the kernel.

### Data paths in the EDA notebooks

The EDA notebooks do not share one data path, so you may need to adjust them before running:

| Notebook | Data location it expects |
|---|---|
| `DataIngestion_Subsample.ipynb` | Reads `/data/raw/`, writes `/data/subsampled/` |
| `Cart_to_Purchase_EDA.ipynb` | Tries `/content/subsampled`, `/data/subsampled`, `~/data/subsampled` (first match wins) |
| `ItemCategoryEDA.ipynb` | `data/*_subsampled.parquet` and `data/product_properties.parquet`, relative to the notebook's working directory |
| `event_level_eda.ipynb` | `*_subsampled.parquet` in the current directory |
| `preliminary_eda.ipynb` | Raw `*.parquet` files in the current directory |
