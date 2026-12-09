"""Stage 1a/1b: load, audit (before mutating), and clean."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURES, NON_NEG, TARGET, banner, norm_key


def read_table(path):
    """Read .csv/.tsv/.txt via read_csv and .xlsx/.xls via read_excel, chosen by extension."""
    ext = Path(path).suffix.lower()
    if ext in (".csv", ".txt"):
        return pd.read_csv(path)
    if ext == ".tsv":
        return pd.read_csv(path, sep="\t")
    if ext in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type '{ext}'. Use .csv, .xlsx or .xls")


def load_and_normalize(path):
    """Load the dataset and map headers to canonical names (case/space/punctuation-insensitive)."""
    df = read_table(path)
    canon = {norm_key(c): c for c in FEATURES + [TARGET]}
    df.columns = [canon.get(norm_key(c), norm_key(c)) for c in df.columns]
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    assert not missing, f"Missing expected columns {missing}. Found: {list(df.columns)}"
    print("Columns after normalization:", list(df.columns))
    return df


def audit(df):
    """Print the audit BEFORE any mutation."""
    banner("STAGE 1a: RAW AUDIT")
    print("Shape:", df.shape)
    print("\nDtypes:\n", df.dtypes)
    miss = df.isna().sum()
    print("\nMissing:\n", pd.DataFrame({"count": miss, "pct": (miss / len(df) * 100).round(2)}))
    print("\nExact duplicate rows:", df.duplicated().sum())
    print("\nPotability counts:\n", df[TARGET].value_counts(dropna=False))
    print("\nPotability proportions:\n", df[TARGET].value_counts(dropna=False, normalize=True).round(4))
    num = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    print("\nDescribe:\n", num.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T.round(3))
    print("\nDomain violations: ph outside [0,14]:", int(((num["ph"] < 0) | (num["ph"] > 14)).sum()))
    for c in NON_NEG:
        print(f"  negative {c}: {int((num[c] < 0).sum())}")


def clean(df):
    """Coerce, filter target, dedupe, null impossible values, log outliers (no clipping)."""
    banner("STAGE 1b: CLEANING")
    df = df.copy()
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    tgt = pd.to_numeric(df[TARGET], errors="coerce")
    keep = tgt.isin([0, 1])
    print("Dropped rows with missing/invalid Potability:", int((~keep).sum()))
    df = df.loc[keep].copy()
    df[TARGET] = tgt[keep].astype(int)
    n = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print("Dropped exact duplicates:", n - len(df))

    bad_ph = (df["ph"] < 0) | (df["ph"] > 14)
    df.loc[bad_ph, "ph"] = np.nan
    print("ph set to NaN (outside 0-14):", int(bad_ph.sum()))
    for c in NON_NEG:
        neg = df[c] < 0
        df.loc[neg, c] = np.nan
        print(f"{c} set to NaN (negative): {int(neg.sum())}")

    rows = []  # plausible extremes are LOGGED only; trees are robust to them
    for c in FEATURES:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo99, hi99 = s.quantile([0.01, 0.99])
        rows.append({"feature": c,
                     "iqr_outliers": int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()),
                     "outside_p1_p99": int(((s < lo99) | (s > hi99)).sum())})
    print("\nOutlier log (not clipped):\n", pd.DataFrame(rows).set_index("feature"))
    print("Clean shape:", df.shape)
    return df
