"""
Optimization round (scenario B features + engineered features), seed 42.
Usage: python optimize.py <orig|family> <csv>
- Same train/test split as run_analysis.py (grouped by Cod_SPro, stratified, seed 42).
- NOTE: the test set was already evaluated once in run_analysis.py. Model selection here uses
  training-portion CV only; the test set is scored once more at the end (second look, disclosed).
- Out-of-fold (OOF) probabilities from shared folds -> blends chosen by OOF accuracy.
"""
import sys, json, itertools, warnings
import numpy as np, pandas as pd
from scipy.stats import beta
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix, recall_score
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
SEED = 42
mode, path = sys.argv[1], sys.argv[2]

FAMILY = {
    "INDUSTRIAL ENGINEERING": "Industrial/Production", "PRODUCTION ENGINEERING": "Industrial/Production",
    "PRODUCTIVITY AND QUALITY ENGINEERING": "Industrial/Production", "TEXTILE ENGINEERING": "Industrial/Production",
    "CIVIL ENGINEERING": "Civil/Geomatics", "CIVIL CONSTRUCTIONS": "Civil/Geomatics",
    "CATASTRAL ENGINEERING AND GEODESY": "Civil/Geomatics", "TOPOGRAPHIC ENGINEERY": "Civil/Geomatics",
    "TRANSPORTATION AND ROAD ENGINEERING": "Civil/Geomatics",
    "MECHANICAL ENGINEERING": "Mechanical/Aeronautical", "AERONAUTICAL ENGINEERING": "Mechanical/Aeronautical",
    "CHEMICAL ENGINEERING": "Chemical",
    "ELECTRONIC ENGINEERING": "Electrical/Electronic", "ELECTRIC ENGINEERING": "Electrical/Electronic",
    "ELECTRIC ENGINEERING AND TELECOMMUNICATIONS": "Electrical/Electronic",
    "MECHATRONICS ENGINEERING": "Mechatronics/Automation", "ELECTROMECHANICAL ENGINEERING": "Mechatronics/Automation",
    "INDUSTRIAL AUTOMATIC ENGINEERING": "Mechatronics/Automation", "CONTROL ENGINEERING": "Mechatronics/Automation",
    "AUTOMATION ENGINEERING": "Mechatronics/Automation",
    "INDUSTRIAL CONTROL AND AUTOMATION ENGINEERING": "Mechatronics/Automation",
}

df = pd.read_csv(path, encoding="latin-1")
df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
for c in df.columns:
    if not pd.api.types.is_numeric_dtype(df[c]):
        df[c] = df[c].astype(str).str.strip()

# engineered features (row-wise only, so no leakage across rows)
s11 = ["MAT_S11", "CR_S11", "CC_S11", "BIO_S11", "ENG_S11"]
df["S11_MEAN"] = df[s11].mean(axis=1)
df["S11_STD"] = df[s11].std(axis=1)
df["MAT_MINUS_CR"] = df["MAT_S11"] - df["CR_S11"]
df["STEM_MINUS_SOC"] = df[["MAT_S11", "BIO_S11"]].mean(axis=1) - df[["CR_S11", "CC_S11"]].mean(axis=1)
df["CITY"] = df["UNIVERSITY"].str.rsplit("-", n=1).str[-1]
df["UNI_CITY_GENDER"] = df["UNIVERSITY"] + "|" + df["GENDER"]

TARGET = "ACADEMIC_PROGRAM"
y_all = df[TARGET].map(FAMILY) if mode == "family" else df[TARGET]
assert y_all.notna().all()
cat = ["GENDER", "EDU_FATHER", "EDU_MOTHER", "OCC_FATHER", "OCC_MOTHER", "STRATUM", "SISBEN", "PEOPLE_HOUSE",
       "INTERNET", "TV", "COMPUTER", "WASHING_MCH", "MIC_OVEN", "CAR", "DVD", "FRESH", "PHONE", "MOBILE",
       "REVENUE", "JOB", "SCHOOL_NAT", "SCHOOL_TYPE", "UNIVERSITY", "CITY", "UNI_CITY_GENDER"]
num = ["SEL", "SEL_IHE"] + s11 + ["S11_MEAN", "S11_STD", "MAT_MINUS_CR", "STEM_MINUS_SOC"]
X, y, groups = df[cat + num], y_all, df["Cod_SPro"]
classes = sorted(y.unique())

tr_idx, te_idx = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, groups))
Xtr, ytr, gtr = X.iloc[tr_idx].reset_index(drop=True), y.iloc[tr_idx].reset_index(drop=True), groups.iloc[tr_idx].reset_index(drop=True)
Xte, yte = X.iloc[te_idx].reset_index(drop=True), y.iloc[te_idx].reset_index(drop=True)
assert set(gtr).isdisjoint(set(groups.iloc[te_idx]))
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xtr, ytr, gtr))
cls_arr = np.array(classes)
ytr_i = pd.Categorical(ytr, categories=classes).codes

def lr_model(C):
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False), cat),
                             ("n", StandardScaler(), num)])
    return Pipeline([("p", pre), ("m", LogisticRegression(C=C, max_iter=3000, random_state=SEED))])

def lgb_model(leaves, lr, n, mcs):
    pre = ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
                             ("n", "passthrough", num)])
    return Pipeline([("p", pre), ("m", LGBMClassifier(num_leaves=leaves, learning_rate=lr, n_estimators=n, min_child_samples=mcs,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, cat_smooth=20, min_data_per_group=20,
                     random_state=SEED, n_jobs=4, verbose=-1))])

class CB:
    def __init__(self, depth, lr, it): self.depth, self.lr, self.it = depth, lr, it
    def fit(self, X, y):
        self.m = CatBoostClassifier(iterations=self.it, depth=self.depth, learning_rate=self.lr, loss_function="MultiClass",
                                    random_seed=SEED, verbose=0, thread_count=4, l2_leaf_reg=5, cat_features=list(range(len(cat))))
        self.m.fit(X, y); self.classes_ = np.array(self.m.classes_); return self
    def predict_proba(self, X): return self.m.predict_proba(X)

def oof_proba(make):
    P = np.zeros((len(Xtr), len(classes)))
    for tri, vai in folds:
        m = make().fit(Xtr.iloc[tri], ytr.iloc[tri])
        pr = m.predict_proba(Xtr.iloc[vai])
        P[np.ix_(vai, [classes.index(c) for c in m.classes_])] = pr      # classes missing from a fold stay 0
    return P

def fold_accs(P):
    pred = P.argmax(1)
    return np.array([(pred[v] == ytr_i[v]).mean() for _, v in folds])

grid = {
    "LR C=0.3": lambda: lr_model(0.3), "LR C=1": lambda: lr_model(1.0),
    "LGBM l8 lr.05 n150": lambda: lgb_model(8, 0.05, 150, 20),
    "LGBM l15 lr.03 n250": lambda: lgb_model(15, 0.03, 250, 20),
    "CatBoost d4 lr.15": lambda: CB(4, 0.15, 250),
    "CatBoost d5 lr.1": lambda: CB(5, 0.10, 400),
}
oof = {}
for name, mk in grid.items():
    oof[name] = oof_proba(mk); a = fold_accs(oof[name])
    print(f"[{mode}] {name}: CV acc {a.mean():.4f}±{a.std(ddof=1):.4f}", flush=True)

# blends of top-3 individual models (equal weight, chosen by OOF accuracy)
ranked = sorted(oof, key=lambda k: -fold_accs(oof[k]).mean())
cands = dict(oof)
for r in (2, 3):
    for combo in itertools.combinations(ranked[:4], r):
        cands["BLEND " + "+".join(combo)] = np.mean([oof[c] for c in combo], axis=0)
table = []
for name, P in cands.items():
    a = fold_accs(P); pred = P.argmax(1)
    table.append(dict(model=name, cv_acc_mean=a.mean(), cv_acc_std=a.std(ddof=1),
                      macro_f1=f1_score(ytr_i, pred, average="macro"), bal_acc=balanced_accuracy_score(ytr_i, pred)))
table.sort(key=lambda r: -r["cv_acc_mean"])
for t in table[:8]: print(f"[{mode}] RANK {t['model']}: {t['cv_acc_mean']:.4f}±{t['cv_acc_std']:.4f} F1 {t['macro_f1']:.4f} bal {t['bal_acc']:.4f}", flush=True)

# ---- winner refit on full training portion, test scored once ----
win = table[0]["model"]
parts = win.replace("BLEND ", "").split("+") if win.startswith("BLEND") else [win]
def full_proba(m, X_):
    out = np.zeros((len(X_), len(classes)))
    out[:, [classes.index(c) for c in m.classes_]] = m.predict_proba(X_)
    return out
Pte = np.mean([full_proba(grid[p]().fit(Xtr, ytr), Xte) for p in parts], axis=0)
pred = cls_arr[Pte.argmax(1)]
n = len(yte); k = int((pred == yte.values).sum())
lo, hi = beta.ppf(0.025, k, n - k + 1), beta.ppf(0.975, k + 1, n - k)
base = float((yte == ytr.value_counts().idxmax()).mean())
rec = recall_score(yte, pred, labels=classes, average=None, zero_division=0)
res = dict(mode=mode, winner=win, cv_table=table, n_test=n, accuracy=k / n, ci95=[lo, hi],
           macro_f1=f1_score(yte, pred, average="macro", zero_division=0),
           balanced_accuracy=balanced_accuracy_score(yte, pred), majority_baseline=base,
           per_class_recall=dict(zip(classes, map(float, rec))),
           support=yte.value_counts().reindex(classes).fillna(0).astype(int).to_dict())
json.dump(res, open(f"opt_results_{mode}.json", "w"), indent=1, default=float)
pd.DataFrame(confusion_matrix(yte, pred, labels=classes), index=classes, columns=classes).to_csv(f"opt_confusion_{mode}.csv")
print(f"[{mode}] WINNER {win} TEST acc {k/n:.4f} CI [{lo:.4f},{hi:.4f}] macroF1 {res['macro_f1']:.4f} base {base:.4f}", flush=True)
