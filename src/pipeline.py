"""CLI entry point.

Usage:
    python src/pipeline.py --data data/water_potability.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make `water_potability` importable

from water_potability.data import audit, clean, load_and_normalize  # noqa: E402
from water_potability.evaluation import run_stage3  # noqa: E402
from water_potability.modeling import run_stage2  # noqa: E402
from water_potability.preprocessing import split_and_impute  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="Water potability tree-model pipeline")
    ap.add_argument("--data", default="data/water_potability.csv", help="Path to .csv/.xlsx/.xls file")
    args = ap.parse_args(argv)
    assert Path(args.data).exists(), f"Dataset not found: {args.data}"
    raw = load_and_normalize(args.data)
    audit(raw)
    df = clean(raw)
    X_train, X_test, y_train, y_test = split_and_impute(df)
    run_stage2(X_train, y_train)
    run_stage3(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()
