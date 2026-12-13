"""
Resampling-leakage demonstration (merged-family target, 6 classes, seed 42).
Usage: python leak_demo.py <csv>
Same train/test split as compare_imbalance.py; random forest (150 trees) in every arm.
  PROPER      : oversample INSIDE each training fold (imblearn pipeline), grouped folds
  NAIVE-ROS   : random-oversample the whole training portion first, then ordinary stratified CV
  NAIVE-SMOTE : SMOTE on the encoded training portion first, then ordinary stratified CV
Each arm also scores a model fit on the (resampled) training portion against the untouched real test set.
"""
import sys, json, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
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
def rf(): return RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=4)
def bal(yv):
    top = int(pd.Series(yv).value_counts().max()); return {c: top for c in pd.Series(yv).unique()}
res = {}

pipe = Pipeline([("p", ohe()), ("o", RandomOverSampler(sampling_strategy=bal, random_state=SEED)), ("m", rf())])
accs, f1s = [], []
for tri, vai in folds:
    pipe.fit(Xtr.iloc[tri], ytr.iloc[tri]); pr = pipe.predict(Xtr.iloc[vai])
    accs.append(accuracy_score(ytr.iloc[vai], pr)); f1s.append(f1_score(ytr.iloc[vai], pr, average="macro"))
pipe.fit(Xtr, ytr); pt = pipe.predict(Xte)
res["PROPER (resample inside folds)"] = dict(cv_acc=float(np.mean(accs)), cv_acc_sd=float(np.std(accs, ddof=1)), cv_f1=float(np.mean(f1s)),
    test_acc=float(accuracy_score(yte, pt)), test_f1=float(f1_score(yte, pt, average="macro")))
print("PROPER", res["PROPER (resample inside folds)"], flush=True)

enc = ohe().fit(Xtr); Etr = enc.transform(Xtr); Ete = enc.transform(Xte)
for name, smp in [("NAIVE random oversampling", RandomOverSampler(sampling_strategy=bal, random_state=SEED)),
                  ("NAIVE SMOTE", SMOTE(sampling_strategy=bal, k_neighbors=5, random_state=SEED))]:
    Er, yr = smp.fit_resample(Etr, ytr)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    sc = cross_val_score(rf(), Er, yr, cv=skf, scoring="accuracy"); sf = cross_val_score(rf(), Er, yr, cv=skf, scoring="f1_macro")
    pt = rf().fit(Er, yr).predict(Ete)
    res[name] = dict(cv_acc=float(sc.mean()), cv_acc_sd=float(sc.std(ddof=1)), cv_f1=float(sf.mean()), n_resampled=int(len(yr)),
        test_acc=float(accuracy_score(yte, pt)), test_f1=float(f1_score(yte, pt, average="macro")))
    print(name, res[name], flush=True)
json.dump(res, open("leak_demo.json", "w"), indent=1)
print("DONE", flush=True)
