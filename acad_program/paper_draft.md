# Predicting engineering program enrollment from student background and institution: a leakage-aware benchmark

*Draft methods and results. All figures were computed in this repository (seed 42); nothing here is quoted from the literature.*

## 1. Research question

Can the engineering program a student enrolled in be predicted from information available at enrollment (socioeconomic background, Saber 11 scores and the institution)? We treat this as prediction of an observed enrollment, not as a statement about which program suits a student.

## 2. Data

The file contains 12,411 students from one Saber Pro cohort (2018), linked to their Saber 11 results (2012–2014). Each row is one student, with 44 usable columns after dropping one empty column. The target, `ACADEMIC_PROGRAM`, has 21 classes and is heavily imbalanced: Industrial Engineering is 42.85% and Civil Engineering 26.75% (together 69.6%), while 15 programs are each under 1% and two have a single student.

*Provenance.* The structure matches the Delahoz-Dominguez et al. engineering dataset ([PMC7182701](https://pmc.ncbi.nlm.nih.gov/articles/PMC7182701/); a related linked collection is on [Mendeley Data](https://data.mendeley.com/datasets/jg6kkv8mg6/1)). We could not open the paper from our environment, so the origin, license and intended use are unconfirmed and no published benchmark is cited.

## 3. Leakage audit and evaluation design

- **Identifiers removed:** `COD_S11`, `Cod_SPro`; `SCHOOL_NAME` (3,735 levels) was dropped as a near-identifier.
- **Post-prediction-point variables:** the ten Saber Pro outputs (`QR_PRO`, `CR_PRO`, `CC_PRO`, `ENG_PRO`, `WC_PRO`, `FEP_PRO`, `G_SC`, `PERCENTILE`, `2ND_DECILE`, `QUARTILE`) exist only after the degree. They were excluded from the main analysis and used only in one exploratory scenario.
- **Duplicate students:** 16 `Cod_SPro` values appear twice with different Saber 11 IDs (same university, program and Saber Pro score), which looks like a repeated Saber 11 attempt. Splits were therefore grouped by `Cod_SPro`.
- **Institution as a proxy:** `UNIVERSITY` is known at enrollment but is a strong proxy for the program. Guessing each university's most common program scores 60.0% in-sample (134 universities, 283 university–program pairs).
- **Split:** one stratified, student-grouped 80/20 split (9,928 train, 2,483 test); five-fold stratified-grouped CV on the training part with identical folds for all models. Imputation, encoding and scaling were fit inside folds. No resampling was used in the main analysis.

We report three feature scenarios: **A** background + Saber 11 only; **B** (main) A + university + institution socioeconomic level; **C** B + Saber Pro scores (post-hoc, exploratory).

## 4. Results

### 4.1 Model comparison (scenario B, CV on training data)

| Model | CV accuracy | Macro F1 | Balanced acc. |
|---|---|---|---|
| Majority baseline | 0.429 ± 0.000 | 0.031 | 0.052 |
| CatBoost | **0.610 ± 0.008** | 0.386 | 0.371 |
| Logistic regression | 0.602 ± 0.007 | 0.334 | 0.304 |
| Random forest | 0.584 ± 0.011 | 0.356 | 0.327 |
| HistGradientBoosting | 0.502 ± 0.060 | 0.232 | 0.306 |

### 4.2 Held-out test

| Scenario | Features | Test accuracy (95% CI) | Macro F1 |
|---|---|---|---|
| A | background + Saber 11 | 0.437 (0.417–0.457) | 0.046 |
| **B (main)** | + university | **0.609 (0.589–0.628)** | 0.370 |
| C | + Saber Pro (post-hoc) | 0.624 (0.604–0.643) | 0.374 |

The chosen model (CatBoost) scored 60.9% on the test set, consistent with its CV accuracy of 61.0% and 18 points above the 42.9% baseline. It did **not** reach 90%. Without the institution (A), accuracy is essentially the baseline. Adding post-degree scores (C) changed accuracy by 1.5 points, within the overlap of the intervals.

### 4.3 Errors

Recall tracks class size: Industrial 78%, Chemical 65%, Civil 63%, but Electronic 27%, Mechanical 23% and Electric 0% (56 test students). The dominant confusion is between the two largest programs (Civil→Industrial 192, Industrial→Civil 155 test errors), followed by Mechanical and Electronic students predicted as Industrial or Civil.

### 4.4 Further optimization

Adding engineered features (Saber 11 mean/spread and contrasts, university city) and blending two CatBoost models with logistic regression gave a CV accuracy of 0.614 ± 0.011 and a test accuracy of 0.612 (0.592–0.631), macro F1 0.412. The accuracy difference from the main model (+0.3 points) is far inside the confidence interval.

### 4.5 Merged program families and imbalance handling

Merging the 21 programs into six families raised test accuracy to 0.626 (0.606–0.645; baseline 0.436) with macro F1 0.522. This is an easier, different task and is not directly comparable to Section 4.2. On the family task we compared imbalance strategies with shared folds (logistic regression):

| Strategy | CV accuracy | CV macro F1 | CV balanced acc. |
|---|---|---|---|
| None | 0.605 | 0.517 | 0.486 |
| Class weights | 0.542 | 0.501 | 0.625 |
| Class weights + prior adjustment | 0.589 | 0.532 | 0.579 |
| Oversampling + balanced forest | 0.542 | 0.516 | 0.544 |

Class weights roughly doubled recall for the smaller families but cost 6 accuracy points; prior adjustment recovered part of that. The macro F1 differences are small (about 0.03, with CV spreads near 0.01).

## 5. Discussion

The main finding is a limit: with student background and Saber 11 scores, the program is barely predictable, and almost all of the achievable accuracy comes from knowing the university, which mostly reveals which programs a school offers. A 90% target is out of reach here, and tuning, feature engineering, blending and imbalance handling each changed accuracy by about a point or less. The likely missing information is what drives program choice itself, such as interests, admission cutoffs and capacity, none of which are recorded.

## 6. Limitations

One cohort and one country; very small classes make per-class estimates noisy; hyperparameters were tuned on the same folds used to report CV (slightly optimistic); the test set was scored again in later rounds, so only the CV rankings are clean; the paper behind the data could not be read, so the dataset's documentation and any prior benchmarks are unverified.

## 7. Suggested next steps

Verify provenance and related work; add admission-level information; use nested CV with repeated seeds and paired significance tests; add subgroup fairness and interpretability analyses (permutation importance, SHAP).
