"""
Predict ACADEMIC_PROGRAM (21 engineering programs, Colombia, Saber 11 -> Saber Pro 2018 cohort).

Usage:  python run_analysis.py <scenario> <path_to_csv>
  scenario A : student background + Saber 11 only        (no institution)
  scenario B : A + UNIVERSITY + SEL_IHE                   (known at enrollment)  <- MAIN analysis
  scenario C : B + Saber Pro outcomes                     (post-hoc; NOT valid for the stated use, exploratory)

Everything random is seeded with SEED. All preprocessing lives inside sklearn Pipelines,
so it is refit inside every CV training fold. No resampling is used.
"""
import sys, json, warnings
import numpy as np, pandas as pd
from scipy.stats import beta
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             recall_score, confusion_matrix)
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin


class CB(BaseEstimator, ClassifierMixin):
    """sklearn-clonable CatBoost wrapper; first n_cat columns are categorical strings."""
    def __init__(self, n_cat=0, depth=6, learning_rate=0.1, iterations=250, seed=42):
        self.n_cat, self.depth, self.learning_rate, self.iterations, self.seed = n_cat, depth, learning_rate, iterations, seed

    def fit(self, X, y):
        self.m_ = CatBoostClassifier(iterations=self.iterations, depth=self.depth, learning_rate=self.learning_rate,
                                     loss_function="MultiClass", random_seed=self.seed, verbose=0, thread_count=4,
                                     cat_features=list(range(self.n_cat)))
        self.m_.fit(X, y)
        self.classes_ = np.array(self.m_.classes_)
        return self

    def predict(self, X):
        return self.m_.predict(X).ravel()

    def predict_proba(self, X):
        return self.m_.predict_proba(X)

warnings.filterwarnings("ignore")
SEED = 42
scenario, path = sys.argv[1], sys.argv[2]

df = pd.read_csv(path, encoding="latin-1")
df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])      # empty column
for c in df.select_dtypes("object").columns.tolist() + [c for c in df.columns if str(df[c].dtype).startswith("str")]:
    df[c] = df[c].astype(str).str.strip()

TARGET = "ACADEMIC_PROGRAM"
GROUP = "Cod_SPro"                      # same Saber Pro record appears under 2 Saber 11 IDs in 16 cases
IDS = ["COD_S11", "Cod_SPro"]           # identifiers: never features
HIGH_CARD = ["SCHOOL_NAME"]             # 3,735 levels, near-identifier -> dropped
BACKGROUND_CAT = ["GENDER", "EDU_FATHER", "EDU_MOTHER", "OCC_FATHER", "OCC_MOTHER", "STRATUM", "SISBEN",
                  "PEOPLE_HOUSE", "INTERNET", "TV", "COMPUTER", "WASHING_MCH", "MIC_OVEN", "CAR", "DVD",
                  "FRESH", "PHONE", "MOBILE", "REVENUE", "JOB", "SCHOOL_NAT", "SCHOOL_TYPE"]
BACKGROUND_NUM = ["SEL", "MAT_S11", "CR_S11", "CC_S11", "BIO_S11", "ENG_S11"]
PRO_NUM = ["QR_PRO", "CR_PRO", "CC_PRO", "ENG_PRO", "WC_PRO", "FEP_PRO", "G_SC", "PERCENTILE",
           "2ND_DECILE", "QUARTILE"]
cat, num = list(BACKGROUND_CAT), list(BACKGROUND_NUM)
if scenario in "BC":
    cat += ["UNIVERSITY"]; num += ["SEL_IHE"]
if scenario == "C":
    num += PRO_NUM

X, y, groups = df[cat + num], df[TARGET], df[GROUP]
classes = sorted(y.unique())

# ---- 80/20 split, stratified by program, grouped by Saber Pro record (no group in both sets) ----
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
tr_idx, te_idx = next(sgkf.split(X, y, groups))
Xtr, ytr, gtr = X.iloc[tr_idx], y.iloc[tr_idx], groups.iloc[tr_idx]
Xte, yte = X.iloc[te_idx], y.iloc[te_idx]
assert set(gtr).isdisjoint(set(groups.iloc[te_idx]))

# same folds for every model (list of index arrays => identical splits)
cv_folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(Xtr, ytr, gtr))

# ---- preprocessors (fit inside each training fold because they are pipeline steps) ----
def ohe_pre(scale=True):
    return ColumnTransformer([
        ("c", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False), cat),
        ("n", StandardScaler() if scale else "passthrough", num)])

def ord_pre():
    return ColumnTransformer([
        ("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
        ("n", "passthrough", num)])

models = {
    "Majority baseline": (Pipeline([("p", ohe_pre()), ("m", DummyClassifier(strategy="most_frequent"))]), {}),
    "Logistic regression": (Pipeline([("p", ohe_pre()),
                                      ("m", LogisticRegression(max_iter=3000, random_state=SEED))]),
                            {"m__C": [0.03, 0.1, 0.3, 1.0]}),
    "Random forest": (Pipeline([("p", ohe_pre(False)),
                                ("m", RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=4))]),
                      {"m__max_features": ["sqrt", 0.3], "m__min_samples_leaf": [1, 3]}),
    "HistGradientBoosting": (Pipeline([("p", ord_pre()),
                                       ("m", HistGradientBoostingClassifier(
                                           categorical_features=[True] * len(cat) + [False] * len(num),
                                           max_iter=150, early_stopping=False, random_state=SEED))]),
                             {"m__learning_rate": [0.05, 0.1], "m__max_leaf_nodes": [8, 20]}),
    "CatBoost": (Pipeline([("m", CB(n_cat=len(cat), seed=SEED))]),
                 {"m__depth": [4, 6], "m__learning_rate": [0.08, 0.15]}),
}

scoring = {"acc": "accuracy", "macro_f1": "f1_macro", "bal_acc": "balanced_accuracy"}
results, fitted = [], {}
for name, (pipe, grid) in models.items():
    Xt = Xtr
    if name == "CatBoost":      # CatBoost wants raw categoricals as strings
        Xt = Xtr.copy()
    if grid:
        gs = GridSearchCV(pipe, grid, cv=cv_folds, scoring="accuracy", n_jobs=1, refit=False)
        gs.fit(Xt, ytr)
        best = gs.best_params_
        pipe.set_params(**best)
    else:
        best = {}
    cvr = cross_validate(pipe, Xt, ytr, cv=cv_folds, scoring=scoring, n_jobs=1)
    # per-class recall pooled over out-of-fold predictions
    from sklearn.model_selection import cross_val_predict
    oof = cross_val_predict(pipe, Xt, ytr, cv=cv_folds)
    rec = recall_score(ytr, oof, labels=classes, average=None, zero_division=0)
    results.append(dict(model=name, params={k: (v if not isinstance(v, np.floating) else float(v)) for k, v in best.items()},
                        cv_acc_mean=cvr["test_acc"].mean(), cv_acc_std=cvr["test_acc"].std(ddof=1),
                        cv_macro_f1_mean=cvr["test_macro_f1"].mean(), cv_macro_f1_std=cvr["test_macro_f1"].std(ddof=1),
                        cv_bal_acc_mean=cvr["test_bal_acc"].mean(), cv_bal_acc_std=cvr["test_bal_acc"].std(ddof=1),
                        oof_recall=dict(zip(classes, map(float, rec)))))
    fitted[name] = pipe
    print(f"[{scenario}] {name}: acc {results[-1]['cv_acc_mean']:.4f}±{results[-1]['cv_acc_std']:.4f} "
          f"F1 {results[-1]['cv_macro_f1_mean']:.4f} balacc {results[-1]['cv_bal_acc_mean']:.4f} {best}", flush=True)

# ---- winner = highest mean CV accuracy, refit on full training portion, test ONCE ----
winner = max(results, key=lambda r: r["cv_acc_mean"])["model"]
final = fitted[winner].fit(Xtr, ytr)
pred = final.predict(Xte)
n, k = len(yte), int((pred == yte.values).sum())
lo = beta.ppf(0.025, k, n - k + 1); hi = beta.ppf(0.975, k + 1, n - k)       # Clopper-Pearson 95% CI
cm = confusion_matrix(yte, pred, labels=classes)
test = dict(winner=winner, n_train=len(ytr), n_test=n, accuracy=k / n, ci95=[lo, hi],
            macro_f1=f1_score(yte, pred, average="macro", zero_division=0),
            balanced_accuracy=balanced_accuracy_score(yte, pred),
            majority_baseline_test_acc=float((yte == ytr.value_counts().idxmax()).mean()),
            per_class_recall=dict(zip(classes, map(float, recall_score(yte, pred, labels=classes, average=None, zero_division=0)))),
            test_support=yte.value_counts().reindex(classes).fillna(0).astype(int).to_dict())
pd.DataFrame(cm, index=classes, columns=classes).to_csv(f"confusion_{scenario}.csv")
json.dump(dict(scenario=scenario, n_features=len(cat) + len(num), cv=results, test=test),
          open(f"results_{scenario}.json", "w"), indent=1, default=float)
print(f"[{scenario}] WINNER {winner}  TEST acc {k/n:.4f} CI [{lo:.4f},{hi:.4f}] macroF1 {test['macro_f1']:.4f}", flush=True)
