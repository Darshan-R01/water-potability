"""Stage 1c: leak-free split, then imputation fit on the training set only."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from .config import FEATURES, SEED, TARGET, TEST_SIZE, banner


def split_and_impute(df):
    """Split FIRST, then fit the imputer on train only."""
    banner("STAGE 1c: LEAK-FREE SPLIT + IMPUTATION")
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)
    imp = SimpleImputer(strategy="median", add_indicator=True)
    imp.fit(X_train)
    assert not np.isnan(imp.statistics_).any(), "A feature is entirely NaN in train."
    names = FEATURES + [f"{FEATURES[i]}_isna" for i in imp.indicator_.features_]
    X_train_clean = pd.DataFrame(imp.transform(X_train), columns=names, index=X_train.index)
    X_test_clean = pd.DataFrame(imp.transform(X_test), columns=names, index=X_test.index)
    assert X_train_clean.isna().sum().sum() == 0 and X_test_clean.isna().sum().sum() == 0
    print(f"Train {X_train_clean.shape}, Test {X_test_clean.shape}; features: {names}")
    print("Zero NaNs remaining: OK")
    return X_train_clean, X_test_clean, y_train, y_test
