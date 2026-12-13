"""
Builds every paper figure (PNG 300 dpi + PDF) and table (CSV + LaTeX) from the saved result files.
Usage: python make_figures.py <dataset.csv>      (run from the acad_program folder; no model is retrained)
"""
import sys, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

DATA = sys.argv[1]
os.makedirs("figures", exist_ok=True); os.makedirs("tables", exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"           # categorical slots 1-3 (validated all-pairs)
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#d6e6fa", "#7fb2ee", "#257de0", "#0d3f7a"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.8, "figure.dpi": 100})

def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight", facecolor="white"); plt.close(fig)

def short(s): return (s.replace(" ENGINEERING", "").replace("ENGINEERY", "").title().replace(" And ", " & ").strip())

def table(df, name, caption, index=False, fmt="%.3f"):
    df.to_csv(f"tables/{name}.csv", index=index)
    open(f"tables/{name}.tex", "w").write(df.to_latex(index=index, float_format=lambda v: fmt % v, caption=caption,
                                                     label="tab:" + name, escape=True))

raw = pd.read_csv(DATA, encoding="latin-1")
RB, RA, RC = (json.load(open(f"results_{s}.json")) for s in "BAC")
OO, OF = json.load(open("opt_results_orig.json")), json.load(open("opt_results_family.json"))
IC = json.load(open("imbalance_comparison.json"))

# ---------- Fig 1: class distribution ----------
vc = raw["ACADEMIC_PROGRAM"].value_counts().sort_values()
fig, ax = plt.subplots(figsize=(6.4, 5.4))
ax.barh([short(i) for i in vc.index], vc.values, color=BLUE, height=0.62)
ax.set_xscale("log"); ax.set_xlim(0.8, 12000)
for i, v in enumerate(vc.values): ax.text(v * 1.12, i, f"{v:,} ({v/len(raw)*100:.2f}%)", va="center", fontsize=7.5, color=INK)
ax.set_xlabel("Students (log scale)"); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title("Class distribution of ACADEMIC_PROGRAM (n = 12,411, 21 programs)", loc="left", fontsize=10)
save(fig, "fig1_class_distribution")
cd = pd.DataFrame({"Program": [short(i) for i in vc.index[::-1]], "Students": vc.values[::-1],
                   "Percent": (vc.values[::-1] / len(raw) * 100)})
table(cd, "tab1_class_distribution", "Class distribution of the target variable.", fmt="%.2f")

# ---------- Fig 2: test accuracy by setup, with CIs and 0.9 target ----------
rows = [("Majority baseline", RB["test"]["majority_baseline_test_acc"], None, None),
        ("A: background + Saber 11", RA["test"]["accuracy"], *RA["test"]["ci95"]),
        ("B: + university (main)", RB["test"]["accuracy"], *RB["test"]["ci95"]),
        ("B optimised (blend)", OO["accuracy"], *OO["ci95"]),
        ("C: + Saber Pro (post-hoc)", RC["test"]["accuracy"], *RC["test"]["ci95"]),
        ("Merged families (6 classes)", OF["accuracy"], *OF["ci95"])]
fig, ax = plt.subplots(figsize=(6.4, 3.4)); ys = np.arange(len(rows))[::-1]
for y_, (n, a, lo, hi) in zip(ys, rows):
    ax.barh(y_, a, color=MUTED if n.startswith("Majority") else BLUE, height=0.55)
    if lo is not None: ax.plot([lo, hi], [y_, y_], color=INK, lw=1.1); ax.plot([lo, lo], [y_-.12, y_+.12], color=INK, lw=1.1); ax.plot([hi, hi], [y_-.12, y_+.12], color=INK, lw=1.1)
    ax.text((hi if hi else a) + 0.012, y_, f"{a:.3f}", va="center", fontsize=8)
ax.axvline(0.9, color=ORANGE, lw=1.4, ls="--"); ax.text(0.9, len(rows) - 0.45, "target 0.90", color=INK, fontsize=8, ha="center")
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 1.0)
ax.set_xlabel("Held-out test accuracy (bars) with 95% Clopper-Pearson CI"); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
save(fig, "fig2_test_accuracy_vs_target")
t2 = pd.DataFrame([dict(Setup=n, Accuracy=a, CI_low=lo, CI_high=hi) for n, a, lo, hi in rows])
table(t2, "tab2_test_accuracy", "Held-out test accuracy with 95\\% confidence intervals.")

# ---------- Fig 3 / Table 3: model comparison (scenario B) ----------
cv = pd.DataFrame([dict(Model=r["model"], CV_accuracy=r["cv_acc_mean"], CV_acc_SD=r["cv_acc_std"],
                        Macro_F1=r["cv_macro_f1_mean"], Balanced_acc=r["cv_bal_acc_mean"]) for r in RB["cv"]]).sort_values("CV_accuracy", ascending=False)
table(cv, "tab3_model_comparison", "Five-fold grouped CV on the training portion (scenario B).")
fig, ax = plt.subplots(figsize=(6.0, 3.0)); cv2 = cv.iloc[::-1]
ax.barh(cv2["Model"], cv2["CV_accuracy"], xerr=cv2["CV_acc_SD"], color=[MUTED if m.startswith("Majority") else BLUE for m in cv2["Model"]],
        height=0.55, error_kw=dict(ecolor=INK, lw=1, capsize=2.5))
for i, (a, s) in enumerate(zip(cv2["CV_accuracy"], cv2["CV_acc_SD"])): ax.text(a + s + 0.01, i, f"{a:.3f} ± {s:.3f}", va="center", fontsize=8)
ax.set_xlim(0, 0.85); ax.set_xlabel("Mean CV accuracy ± SD (5 folds)"); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
save(fig, "fig3_model_comparison")

# ---------- Fig 4: confusion matrices (row-normalised heat maps) ----------
def heat(cmcsv, name, title, figsize, short_labels=True, thresh=0.05):
    cm = pd.read_csv(cmcsv, index_col=0); cm = cm.loc[cm.sum(axis=1) > 0]; cm = cm[cm.index]
    norm = cm.div(cm.sum(axis=1), axis=0)
    lab = [short(i) if short_labels else i for i in cm.index]
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(norm.values, cmap=SEQ, vmin=0, vmax=1)
    ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(lab))); ax.set_yticklabels([f"{l} (n={int(n)})" for l, n in zip(lab, cm.sum(axis=1))], fontsize=7)
    for i in range(len(lab)):
        for j in range(len(lab)):
            v = norm.values[i, j]
            if v >= thresh: ax.text(j, i, f"{v*100:.0f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.5 else INK)
    ax.set_xlabel("Predicted program"); ax.set_ylabel("True program"); ax.set_title(title, loc="left", fontsize=10)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Share of true class (row-normalised)", fontsize=8)
    save(fig, name); return cm
cm21 = heat("confusion_B.csv", "fig4a_confusion_21class", "Confusion matrix, scenario B test set (cells show % of the true class; ≥5% labelled)", (8.6, 7.4))
heat("opt_confusion_family.csv", "fig4b_confusion_family", "Confusion matrix, merged families, test set (% of true class)", (6.0, 4.8), short_labels=False, thresh=0.02)
cm21.to_csv("tables/tab4_confusion_counts_21class.csv")
off = [(i, j, int(cm21.loc[i, j])) for i in cm21.index for j in cm21.columns if i != j and cm21.loc[i, j] > 0]
top = pd.DataFrame(sorted(off, key=lambda x: -x[2])[:10], columns=["True", "Predicted", "Errors"])
top[["True", "Predicted"]] = top[["True", "Predicted"]].map(short); table(top, "tab5_top_confusions", "Ten most frequent confusions (scenario B test set).")

# ---------- Fig 5: per-class recall vs support ----------
t = RB["test"]; pc = pd.DataFrame({"support": t["test_support"], "recall": t["per_class_recall"]}); pc = pc[pc.support > 0]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.scatter(pc.support, pc.recall, s=34, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
for n, r in pc.iterrows():
    if r.support >= 50 or r.recall >= 0.9: ax.annotate(short(n), (r.support, r.recall), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
ax.set_xscale("log"); ax.set_ylim(-0.04, 1.08); ax.set_xlabel("Test-set support (students, log scale)"); ax.set_ylabel("Recall")
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title("Recall by program: rare programs are largely missed (scenario B)", loc="left", fontsize=10)
save(fig, "fig5_recall_vs_support")
pc2 = pc.copy(); pc2.index = [short(i) for i in pc2.index]; table(pc2.reset_index().rename(columns={"index": "Program"}).sort_values("support", ascending=False),
                                                              "tab6_per_class_recall", "Per-class test recall and support (scenario B).", fmt="%.2f")

# ---------- Fig 6: imbalance strategies (family task, LR) ----------
ex = {r["experiment"]: r for r in IC["cv"]}
keys = [("None (baseline)", "E0 baseline | LR"), ("Class weights", "E1 merge+weights | LR"),
        ("Weights + prior adjust.", "E2 merge+weights+prior-adjust | LR"), ("Oversample + Balanced RF", "E3 oversample+BalancedRF | BRF")]
met = [("CV accuracy", "cv_acc", BLUE), ("CV macro F1", "cv_macro_f1", ORANGE), ("CV balanced acc.", "cv_bal_acc", AQUA)]
fig, ax = plt.subplots(figsize=(6.8, 3.6)); w = 0.26; x = np.arange(len(keys))
for k, (lab, key, col) in enumerate(met):
    vals = [ex[e][key] for _, e in keys]; ax.bar(x + (k - 1) * w, vals, w * 0.88, color=col, label=lab)
    for xi, v in zip(x + (k - 1) * w, vals): ax.text(xi, v + 0.008, f"{v:.2f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels([k for k, _ in keys], fontsize=8); ax.set_ylim(0, 0.8); ax.set_ylabel("Score")
ax.axhline(0.9, color=ORANGE, lw=0)   # keep scale honest: target lies off this panel
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
save(fig, "fig6_imbalance_strategies")
fam = sorted(ex["E0 baseline | LR"]["recall"]); hm = pd.DataFrame({n: ex[e]["recall"] for n, e in keys}).loc[fam]
fig, ax = plt.subplots(figsize=(6.0, 3.4)); im = ax.imshow(hm.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(hm.shape[1])); ax.set_xticklabels(hm.columns, rotation=20, ha="right", fontsize=8); ax.set_yticks(range(len(fam))); ax.set_yticklabels(fam, fontsize=8)
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]): ax.text(j, i, f"{hm.values[i,j]:.2f}", ha="center", va="center", fontsize=8, color="white" if hm.values[i, j] > 0.55 else INK)
for s in ax.spines.values(): s.set_visible(False)
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("Out-of-fold recall", fontsize=8)
ax.set_title("Recall by family and strategy (CV; logistic regression, last column Balanced RF)", loc="left", fontsize=10); save(fig, "fig7_recall_heatmap_strategies")
t7 = pd.DataFrame([dict(Strategy=n, CV_acc=ex[e]["cv_acc"], CV_acc_SD=ex[e]["cv_acc_sd"], CV_macroF1=ex[e]["cv_macro_f1"], CV_balanced_acc=ex[e]["cv_bal_acc"],
                        Test_acc=IC["test"][e]["acc"], Test_macroF1=IC["test"][e]["macro_f1"]) for n, e in keys])
table(t7, "tab7_imbalance_strategies", "Imbalance strategies on the merged-family task (logistic regression; BRF for the last row).")

# ---------- Fig 8: resampling leakage ----------
if os.path.exists("leak_demo.json"):
    L = json.load(open("leak_demo.json")); names = list(L)
    fig, ax = plt.subplots(figsize=(6.8, 3.6)); x = np.arange(len(names)); w = 0.34
    cvv = [L[n]["cv_acc"] for n in names]; tst = [L[n]["test_acc"] for n in names]
    ax.bar(x - w / 2, cvv, w * 0.9, color=BLUE, label="Reported CV accuracy"); ax.bar(x + w / 2, tst, w * 0.9, color=ORANGE, label="Accuracy on real held-out test set")
    bb = dict(facecolor="white", edgecolor="none", pad=1.2)
    for xi, v in zip(x - w / 2, cvv): ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=8, bbox=bb, zorder=5)
    for xi, v in zip(x + w / 2, tst): ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=8)
    ax.axhline(0.9, color=INK, lw=0.9, ls="--"); ax.text(-0.45, 0.915, "target 0.90", fontsize=8, ha="left")
    ax.set_xticks(x); ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8); ax.set_ylim(0, 1.08); ax.set_ylabel("Accuracy")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    save(fig, "fig8_resampling_leakage")
    table(pd.DataFrame([dict(Protocol=n, **{k: v for k, v in L[n].items()}) for n in names]), "tab8_resampling_leakage",
          "Effect of resampling before cross-validation (merged-family task, random forest).")
print("figures:", sorted(os.listdir("figures"))); print("tables:", sorted(os.listdir("tables")))
