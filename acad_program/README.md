# ACADEMIC_PROGRAM prediction (Saber 11 -> Saber Pro 2018, engineering)
Run: `python run_analysis.py {A|B|C} <dataset.csv>` (seed 42). Needs scikit-learn, pandas, scipy, catboost.
A = background + Saber 11; B = A + UNIVERSITY + SEL_IHE (main); C = B + Saber Pro scores (post-hoc, exploratory).
Outputs: results_*.json, confusion_*.csv, log_*.txt. CatBoost grid is slow (~45 min/scenario on 4 cores).

## Paper figures and tables
`python make_figures.py <dataset.csv>` (needs jinja2) rebuilds everything in `figures/` (PNG 300 dpi + PDF) and `tables/` (CSV + LaTeX) from the saved results.
`leak_demo.py` produces `leak_demo.json` (resampling-before-CV inflation). Figures: 1 class distribution, 2 test accuracy vs 0.90 target,
3 model comparison, 4a/4b confusion heat maps (21 classes / 6 families), 5 recall vs support, 6-7 imbalance strategies, 8 resampling leakage.
