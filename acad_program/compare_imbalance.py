"""
Side-by-side comparison of imbalance strategies on the merged-family target (6 classes).
Usage: python compare_imbalance.py <csv>      (seed 42; same split + same CV folds for every experiment)

  E0  baseline            : family target, no imbalance handling              (reference)
  E1  merge + weights     : class_weight='balanced'
  E2  E1 + prior adjust   : probabilities / prior**alpha, alpha chosen by cross-fitting on OOF predictions
  E3  oversample + BRF    : mild random oversampling (inside each fold) + BalancedRandomForest, no weights, no adjustment

Selection of the best setup uses TRAINING-portion CV only. The test set (already seen in earlier rounds) is scored
once per experiment, for description. Resampling happens only inside training folds (imblearn Pipeline).
"""
import sys, json, warnings
import numpy as np, pandas as pd
from scipy.stats import beta
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score, recall_score
from lightgbm import LGBMClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
from imblearn.ensemble import BalancedRandomForestClassifier

warnings.filterwarnings("ignore")
SEED = 42
path = sys.argv[1]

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
s11 = ["MAT_S11", "CR_S11", "CC_S11", "BIO_S11", "ENG_S11"]
df["S11_MEAN"] = df[s11].mean(axis=1); df["S11_STD"] = df[s11].std(axis=1)
df["MAT_MINUS_CR"] = df["MAT_S11"] - df["CR_S11"]
df["STEM_MINUS_SOC"] = df[["MAT_S11", "BIO_S11"]].mean(axis=1) - df[["CR_S11", "CC_S11"]].mean(axis=1)
df["CITY"] = df["UNIVERSITY"].str.rsplit("-", n=1).str[-1]
cat = ["GENDER", "EDU_FATHER", "EDU_MOTHER", "OCC_FATHER", "OCC_MOTHER", "STRATUM", "SISBEN", "PEOPLE_HOUSE",
       "INTERNET", "TV", "COMPUTER", "WASHING_MCH", "MIC_OVEN", "CAR", "DVD", "FRESH", "PHONE", "MOBILE",
       "REVENUE", "JOB", "SCHOOL_NAT", "SCHOOL_TYPE", "UNIVERSITY", "CITY"]
num = ["SEL", "SEL_IHE"] + s11 + ["S11_MEAN", "S11_STD", "MAT_MINUS_CR", "STEM_MINUS_SOC"]
X, y, groups = df[cat + num], df["ACADEMIC_PROGRAM"].map(FAMILY), df["Cod_SPro"]
assert y.notna().all()
classes = sorted(y.unique()); K = len(classes)

tr_idx, te_idx = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, groups))
Xtr, ytr, gtr = (X.iloc[tr_idx].reset_index(drop=True), y.iloc[tr_idx].reset_index(drop=True), groups.iloc[tr_idx].reset_index(drop=True))
Xte, yte = X.iloc[te_idx].reset_index(drop=True), y.iloc[te_idx].reset_index(drop=True)
assert set(gtr).isdisjoint(set(groups.iloc[te_idx]))
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xtr, ytr, gtr))
ytr_i = pd.Categorical(ytr, categories=classes).codes
yte_i = pd.Categorical(yte, categories=classes).codes
prior = np.bincount(ytr_i, minlength=K) / len(ytr_i)

def ohe():
    return ColumnTransformer([("c", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False), cat),
                              ("n", StandardScaler(), num)])
def ordn():
    return ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
                              ("n", "passthrough", num)])
def lr(w):
    return Pipeline([("p", ohe()), ("m", LogisticRegression(C=1.0, max_iter=3000, class_weight=w, random_state=SEED))])
def lgb(w):
    return Pipeline([("p", ordn()), ("m", LGBMClassifier(num_leaves=15, learning_rate=0.03, n_estimators=250, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, class_weight=w, random_state=SEED, n_jobs=4, verbose=-1))])
def over_brf():
    # mild oversampling: lift every class to at most 25% of the majority class size (never above its natural size)
    def strat(yv):
        counts = pd.Series(yv).value_counts(); target = int(0.25 * counts.max())
        return {c: max(n, target) for c, n in counts.items()}
    return Pipeline([("p", ohe()), ("o", RandomOverSampler(sampling_strategy=strat, random_state=SEED)),
                     ("m", BalancedRandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=4,
                                                          sampling_strategy="all", replacement=True))])

def proba(model, Xa, ya, Xb):
    m = model.fit(Xa, ya); out = np.zeros((len(Xb), K))
    out[:, [classes.index(c) for c in m.classes_]] = m.predict_proba(Xb); return out
def oof(make):
    P = np.zeros((len(Xtr), K))
    for tri, vai in folds: P[vai] = proba(make(), Xtr.iloc[tri], ytr.iloc[tri], Xtr.iloc[vai])
    return P
def adjust(P, a): return P / (prior ** a)
ALPHAS = [-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0]

def crossfit_adjust(P):
    """alpha for each fold chosen (max macro F1) on the OTHER folds' OOF predictions -> no self-tuning."""
    pred = np.zeros(len(ytr_i), dtype=int); chosen = []
    for _, vai in folds:
        other = np.setdiff1d(np.arange(len(ytr_i)), vai)
        best = max(ALPHAS, key=lambda a: f1_score(ytr_i[other], adjust(P[other], a).argmax(1), average="macro"))
        chosen.append(best); pred[vai] = adjust(P[vai], best).argmax(1)
    return pred, chosen

def summarize(name, pred):
    accs = np.array([(pred[v] == ytr_i[v]).mean() for _, v in folds])
    f1s = np.array([f1_score(ytr_i[v], pred[v], average="macro") for _, v in folds])
    return dict(experiment=name, cv_acc=accs.mean(), cv_acc_sd=accs.std(ddof=1), cv_macro_f1=f1s.mean(), cv_macro_f1_sd=f1s.std(ddof=1),
                cv_bal_acc=balanced_accuracy_score(ytr_i, pred),
                recall=dict(zip(classes, map(float, recall_score(ytr_i, pred, labels=range(K), average=None, zero_division=0)))))

rows, oofs = [], {}
makers = {"LR": lr, "LGBM": lgb}
for mname, mk in makers.items():
    P0 = oof(lambda: mk(None)); P1 = oof(lambda: mk("balanced")); oofs[mname] = (P0, P1)
    rows.append(summarize(f"E0 baseline | {mname}", P0.argmax(1)))
    rows.append(summarize(f"E1 merge+weights | {mname}", P1.argmax(1)))
    p2, al = crossfit_adjust(P1)
    r = summarize(f"E2 merge+weights+prior-adjust | {mname}", p2); r["alphas_per_fold"] = al; rows.append(r)
    p0a, _ = crossfit_adjust(P0)                                    # extra reference: adjustment without weights
    rows.append(summarize(f"(ref) baseline+prior-adjust | {mname}", p0a))
    print("done", mname, flush=True)
P3 = oof(over_brf); oofs["BRF"] = (P3,)
rows.append(summarize("E3 oversample+BalancedRF | BRF", P3.argmax(1)))
for r in rows:
    print(f"{r['experiment']:<52} acc {r['cv_acc']:.4f}±{r['cv_acc_sd']:.4f}  macroF1 {r['cv_macro_f1']:.4f}±{r['cv_macro_f1_sd']:.4f}  balacc {r['cv_bal_acc']:.4f}", flush=True)

# ---- test scores (descriptive; selection is by CV macro F1 above) ----
def test_pred(kind, mname):
    if kind == "E3": return proba(over_brf(), Xtr, ytr, Xte).argmax(1)
    mk = makers[mname]
    if kind == "E0": return proba(mk(None), Xtr, ytr, Xte).argmax(1)
    Pte = proba(mk("balanced"), Xtr, ytr, Xte)
    if kind == "E1": return Pte.argmax(1)
    P1 = oofs[mname][1]                                   # E2: alpha chosen on all training OOF, applied to test
    a = max(ALPHAS, key=lambda a: f1_score(ytr_i, adjust(P1, a).argmax(1), average="macro"))
    return adjust(Pte, a).argmax(1)
tests = {}
for r in rows:
    nm = r["experiment"]; k = nm.split(" ")[0]
    if k not in ("E0", "E1", "E2", "E3"): continue
    pr = test_pred(k, nm.split("| ")[-1]); n = len(yte_i); hits = int((pr == yte_i).sum())
    tests[nm] = dict(acc=hits / n, ci=[float(beta.ppf(.025, hits, n - hits + 1)), float(beta.ppf(.975, hits + 1, n - hits))],
                     macro_f1=f1_score(yte_i, pr, average="macro"), bal_acc=balanced_accuracy_score(yte_i, pr),
                     recall=dict(zip(classes, map(float, recall_score(yte_i, pr, labels=range(K), average=None, zero_division=0)))))
    print(f"TEST {nm:<52} acc {tests[nm]['acc']:.4f} [{tests[nm]['ci'][0]:.3f},{tests[nm]['ci'][1]:.3f}] macroF1 {tests[nm]['macro_f1']:.4f} bal {tests[nm]['bal_acc']:.4f}", flush=True)
json.dump(dict(cv=rows, test=tests, n_test=len(yte_i), n_train=len(ytr_i), classes=classes), open("imbalance_comparison.json", "w"), indent=1, default=float)
print("DONE", flush=True)
