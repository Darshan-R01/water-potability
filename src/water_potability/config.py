"""Shared constants and small helpers."""
import re

SEED = 42
TARGET = "Potability"
FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate", "Conductivity",
            "Organic_carbon", "Trihalomethanes", "Turbidity"]
NON_NEG = [c for c in FEATURES if c != "ph"]  # every metric except pH must be >= 0
SCORING = ["roc_auc", "average_precision", "f1", "precision", "recall", "accuracy"]
N_SPLITS = 5
TEST_SIZE = 0.2


def banner(txt):
    print(f"\n{'=' * 80}\n{txt}\n{'=' * 80}")


def norm_key(s):
    """Lowercase and collapse non-alphanumerics so 'Organic Carbon' == 'organic_carbon'."""
    return re.sub(r"[^0-9a-z]+", "_", str(s).strip().lower()).strip("_")
