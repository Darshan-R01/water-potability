"""Stage 2: baseline tree model, stratified CV, permutation importance."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_validate

from .config import N_SPLITS, SCORING, SEED, banner


def make_model(balanced=False):
    return HistGradientBoostingClassifier(
        random_state=SEED, class_weight="balanced" if balanced else None)


def make_cv():
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


def run_stage2(X_train, y_train):
    banner("STAGE 2: BASELINE + 5-FOLD STRATIFIED CV")
    print("y_train counts:\n", y_train.value_counts())
    print("y_train proportions:\n", y_train.value_counts(normalize=True).round(4))
    cv = make_cv()  # identical splits for both models
    out = {}
    for label, bal in [("standard", False), ("class_balanced", True)]:
        res = cross_validate(make_model(bal), X_train, y_train, cv=cv, scoring=SCORING)
        out[label] = {m: (res[f"test_{m}"].mean(), res[f"test_{m}"].std()) for m in SCORING}
    table = pd.DataFrame({k: {m: f"{v[m][0]:.4f} +/- {v[m][1]:.4f}" for m in SCORING}
                          for k, v in out.items()})
    print("\nCV mean +/- std (5 folds):\n", table)

    model = make_model().fit(X_train, y_train)
    pi = permutation_importance(model, X_train, y_train, scoring="roc_auc",
                                n_repeats=10, random_state=SEED)
    imp = pd.DataFrame({"mean": pi.importances_mean, "std": pi.importances_std},
                       index=X_train.columns).sort_values("mean", ascending=False)
    print("\nPermutation importance (train set, roc_auc drop; includes *_isna flags):\n", imp.round(4))
    return out, imp
