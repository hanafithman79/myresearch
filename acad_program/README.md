# ACADEMIC_PROGRAM prediction (Saber 11 -> Saber Pro 2018, engineering)
Run: `python run_analysis.py {A|B|C} <dataset.csv>` (seed 42). Needs scikit-learn, pandas, scipy, catboost.
A = background + Saber 11; B = A + UNIVERSITY + SEL_IHE (main); C = B + Saber Pro scores (post-hoc, exploratory).
Outputs: results_*.json, confusion_*.csv, log_*.txt. CatBoost grid is slow (~45 min/scenario on 4 cores).
