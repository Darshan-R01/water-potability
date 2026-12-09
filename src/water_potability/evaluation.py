"""Stage 3: OOF threshold tuning and one-time final test evaluation."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_predict

from .config import banner
from .modeling import make_cv, make_model


def run_stage3(X_train, X_test, y_train, y_test):
    banner("STAGE 3: OOF THRESHOLD TUNING + FINAL TEST")
    cv = make_cv()
    oof, summary = {}, {}
    for label, bal in [("standard", False), ("class_balanced", True)]:
        oof[label] = cross_val_predict(make_model(bal), X_train, y_train, cv=cv,
                                       method="predict_proba")[:, 1]
        summary[label] = {"oof_roc_auc": roc_auc_score(y_train, oof[label]),
                          "oof_pr_auc": average_precision_score(y_train, oof[label])}
    print("OOF comparison:\n", pd.DataFrame(summary).T.round(4))

    best = max(summary, key=lambda k: summary[k]["oof_pr_auc"])  # selection uses train OOF only
    print(f"\nSelected variant (higher OOF PR-AUC): {best}")
    p = oof[best]

    rows = []
    for t in np.round(np.arange(0.20, 0.801, 0.05), 2):
        pred = (p >= t).astype(int)
        rows.append({"threshold": t,
                     "precision": precision_score(y_train, pred, zero_division=0),
                     "recall": recall_score(y_train, pred, zero_division=0),
                     "f1": f1_score(y_train, pred, zero_division=0)})
    sweep = pd.DataFrame(rows).set_index("threshold")
    print("\nOOF threshold sweep:\n", sweep.round(4))
    t_f1 = float(sweep["f1"].idxmax())
    t_bal = float((sweep["precision"] - sweep["recall"]).abs().idxmin())
    print(f"\nF1-optimal threshold: {t_f1} (F1={sweep.loc[t_f1, 'f1']:.4f}) vs 0.50 "
          f"(F1={sweep.loc[0.5, 'f1']:.4f})")
    print(f"Balanced precision~recall option: {t_bal}")

    model = make_model(best == "class_balanced").fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]  # test set touched exactly once
    print(f"\nTEST roc_auc: {roc_auc_score(y_test, proba):.4f}")
    print(f"TEST PR-AUC (average_precision): {average_precision_score(y_test, proba):.4f}")
    for t in sorted({0.50, t_f1}):
        pred = (proba >= t).astype(int)
        print(f"\n--- TEST @ threshold {t:.2f} ---")
        print("Confusion matrix:\n", confusion_matrix(y_test, pred))
        print(classification_report(y_test, pred, digits=4, zero_division=0))
    return {"variant": best, "threshold_f1": t_f1, "threshold_balanced": t_bal}
