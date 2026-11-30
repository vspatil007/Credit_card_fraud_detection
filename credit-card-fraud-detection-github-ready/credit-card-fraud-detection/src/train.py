"""Train and evaluate a Random Forest fraud classifier."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, recall_score,
    roc_auc_score, ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def train(data_path: Path, output_dir: Path, random_state: int = 42) -> dict:
    df = pd.read_csv(data_path)
    if "Class" not in df.columns:
        raise ValueError("Dataset must contain a 'Class' target column.")
    if df.empty:
        raise ValueError("Dataset is empty.")
    if df["Class"].isna().any():
        raise ValueError("Target column 'Class' contains missing values.")
    if set(df["Class"].unique()) - {0, 1}:
        raise ValueError("Target 'Class' must contain only 0 (normal) and 1 (fraud).")

    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)
    if y.nunique() != 2:
        raise ValueError("Training requires both target classes (0 and 1).")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("All predictor columns must be numeric.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "matthews_corrcoef": float(matthews_corrcoef(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "feature_columns": list(X.columns),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": int(random_state),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "fraud_model.joblib")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    display = ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=["Normal", "Fraud"], values_format="d"
    )
    display.ax_.set_title("Random Forest — Confusion Matrix")
    display.figure_.tight_layout()
    display.figure_.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(display.figure_)

    print(json.dumps({k: v for k, v in metrics.items()
                      if k != "classification_report"}, indent=2))
    print("\nClassification report:\n",
          classification_report(y_test, predictions, zero_division=0))
    print(f"\nSaved model and evaluation outputs to: {output_dir}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "creditcard.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    train(args.data, args.output_dir, args.random_state)


if __name__ == "__main__":
    main()
