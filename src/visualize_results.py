from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path("outputs")
FIG_DIR = BASE_DIR / "figures"
REP_DIR = BASE_DIR / "reports"
FIG_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})

missing_df = pd.DataFrame({
    "feature": [
        "Sulfate", "ph", "Trihalomethanes", "Hardness", "Solids",
        "Chloramines", "Conductivity", "Organic_carbon", "Turbidity"
    ],
    "missing_count": [781, 491, 162, 0, 0, 0, 0, 0, 0],
    "missing_pct": [23.84, 14.99, 4.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
})

class_counts = {"Not Potable (0)": 1998, "Potable (1)": 1278}

cv_metrics = pd.DataFrame({
    "metric": ["roc_auc", "average_precision", "f1", "precision", "recall", "accuracy"],
    "std_mean": [0.6740, 0.5844, 0.4940, 0.5939, 0.4237, 0.6622],
    "std_sd": [0.0169, 0.0180, 0.0204, 0.0074, 0.0288, 0.0057],
    "bal_mean": [0.6635, 0.5726, 0.5048, 0.5267, 0.4863, 0.6290],
    "bal_sd": [0.0120, 0.0078, 0.0228, 0.0151, 0.0396, 0.0095],
})

perm_imp = pd.DataFrame({
    "feature": [
        "ph", "Sulfate", "Hardness", "Solids", "Chloramines",
        "Turbidity", "Conductivity", "Organic_carbon", "Trihalomethanes",
        "ph_isna", "Sulfate_isna", "Trihalomethanes_isna"
    ],
    "mean": [0.1241, 0.1073, 0.0677, 0.0535, 0.0494, 0.0341, 0.0288, 0.0233, 0.0197, 0.0013, 0.0009, 0.0004],
    "std": [0.0055, 0.0043, 0.0022, 0.0036, 0.0031, 0.0017, 0.0011, 0.0015, 0.0010, 0.0002, 0.0001, 0.0001],
})

oof_sweep = pd.DataFrame({
    "threshold": [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
    "precision": [0.4472, 0.4607, 0.4849, 0.5108, 0.5467, 0.5756, 0.5940, 0.6097, 0.6347, 0.6633, 0.6861, 0.7240, 0.7582],
    "recall": [0.8415, 0.7632, 0.6908, 0.6272, 0.5616, 0.4843, 0.4237, 0.3562, 0.3043, 0.2564, 0.2074, 0.1566, 0.1135],
    "f1": [0.5840, 0.5746, 0.5698, 0.5630, 0.5541, 0.5260, 0.4946, 0.4497, 0.4114, 0.3698, 0.3186, 0.2574, 0.1974],
})

cm_050 = np.array([[332, 68], [162, 94]])
cm_020 = np.array([[115, 285], [51, 205]])

oof_sweep.to_csv(REP_DIR / "oof_threshold_sweep.csv", index=False)
cv_metrics.to_csv(REP_DIR / "cv_metrics_summary.csv", index=False)
perm_imp.to_csv(REP_DIR / "permutation_importance.csv", index=False)

summary_payload = {
    "dataset_rows": 3276,
    "train_rows": 2620,
    "test_rows": 656,
    "selected_variant": "standard",
    "oof_roc_auc": 0.6732,
    "oof_pr_auc": 0.5821,
    "test_roc_auc": 0.6357,
    "test_pr_auc": 0.5797,
    "test_threshold_0_50": {"accuracy": 0.6494, "class1_precision": 0.5802, "class1_recall": 0.3672, "class1_f1": 0.4498},
    "test_threshold_0_20": {"accuracy": 0.4878, "class1_precision": 0.4184, "class1_recall": 0.8008, "class1_f1": 0.5496},
}
(REP_DIR / "run_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
m_sorted = missing_df.sort_values("missing_pct", ascending=True)
bars_m = axes[0].barh(m_sorted["feature"], m_sorted["missing_pct"], color="#2b6cb0")
axes[0].set_title("Missing Values by Feature (Raw Dataset, n = 3,276)")
axes[0].set_xlabel("Missing (%)")
axes[0].set_xlim(0, 29)
for bar, pct, cnt in zip(bars_m, m_sorted["missing_pct"], m_sorted["missing_count"]):
    if pct > 0:
        axes[0].text(pct + 0.5, bar.get_y() + bar.get_height() / 2, f"{pct:.2f}% ({cnt})",
                     va="center", fontsize=8.5)

labels_c = list(class_counts.keys())
counts_c = list(class_counts.values())
total_c = sum(counts_c)
bars_c = axes[1].bar(labels_c, counts_c, color=["#4a5568", "#319795"], width=0.5)
axes[1].set_title("Target Class Distribution (Potability)")
axes[1].set_ylabel("Row Count")
axes[1].set_ylim(0, 2350)
for bar, cnt in zip(bars_c, counts_c):
    pct = cnt / total_c * 100
    axes[1].text(bar.get_x() + bar.get_width() / 2, cnt + 45, f"{cnt}\n({pct:.2f}%)",
                 ha="center", va="bottom", fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / "01_missingness_and_class_balance.png")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
x = np.arange(len(cv_metrics))
w = 0.36
axes[0].bar(x - w / 2, cv_metrics["std_mean"], w, yerr=cv_metrics["std_sd"],
            capsize=3, label="Standard", color="#2b6cb0")
axes[0].bar(x + w / 2, cv_metrics["bal_mean"], w, yerr=cv_metrics["bal_sd"],
            capsize=3, label="Class Balanced", color="#dd6b20")
axes[0].set_xticks(x)
axes[0].set_xticklabels(cv_metrics["metric"], rotation=25, ha="right")
axes[0].set_ylim(0, 0.82)
axes[0].set_ylabel("Score (Mean ± SD, 5 Folds)")
axes[0].set_title("5-Fold Stratified CV: Standard vs. Balanced")
axes[0].legend()

imp_sorted = perm_imp.sort_values("mean", ascending=True)
axes[1].barh(imp_sorted["feature"], imp_sorted["mean"], xerr=imp_sorted["std"],
             capsize=3, color="#2f855a")
axes[1].set_xlabel("Mean ROC-AUC Drop on Train Set")
axes[1].set_title("Permutation Importance (Features + *_isna Flags)")
fig.tight_layout()
fig.savefig(FIG_DIR / "02_cv_comparison_and_importance.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(oof_sweep["threshold"], oof_sweep["precision"], marker="o", label="Precision")
ax.plot(oof_sweep["threshold"], oof_sweep["recall"], marker="s", label="Recall")
ax.plot(oof_sweep["threshold"], oof_sweep["f1"], marker="^", linewidth=2.2, label="F1 Score")
ax.axvline(0.50, color="#718096", linestyle="--", label="Default Threshold (0.50)")
ax.axvline(0.20, color="#d53f8c", linestyle=":", linewidth=1.8, label="Max-F1 Threshold (0.20, F1=0.584)")
ax.set_title("Out-of-Fold Threshold Sweep (Potability = 1)")
ax.set_xlabel("Probability Threshold")
ax.set_ylabel("Score")
ax.set_xticks(oof_sweep["threshold"])
ax.set_ylim(0.05, 0.95)
ax.legend(loc="best", fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "03_oof_threshold_sweep.png")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
titles = [
    "Test @ 0.50 (Acc: 64.94%, F1: 0.4498)",
    "Test @ 0.20 (Acc: 48.78%, F1: 0.5496)",
]
matrices = [cm_050, cm_020]
for ax, cm, title in zip(axes, matrices, titles):
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0", "Pred 1"])
    ax.set_yticklabels(["True 0", "True 1"])
    ax.grid(False)
    thresh_val = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh_val else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(FIG_DIR / "04_test_confusion_matrices.png")
plt.close(fig)

print(f"Saved figures to: {FIG_DIR.resolve()}")
print(f"Saved reports to: {REP_DIR.resolve()}")
