"""Imbalance-aware evaluation and artifact export helpers for hate-speech classification."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_binary_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pos_label: int = 1,
) -> dict[str, float | str]:
    """Compute accuracy and minority-class precision, recall, and F1."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    return {
        "model": model_name,
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        f"precision_{pos_label}": round(
            float(precision_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0)), 4
        ),
        f"recall_{pos_label}": round(
            float(recall_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0)), 4
        ),
        f"f1_{pos_label}": round(
            float(f1_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0)), 4
        ),
    }


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str | Path,
    title: str = "Test Confusion Matrix",
) -> np.ndarray:
    """Render and persist a binary confusion matrix heatmap."""
    cm = confusion_matrix(np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int), labels=[0, 1])
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["0", "1"], yticklabels=["0", "1"], ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return cm


def save_comparison_table(rows: list[dict[str, float | str]], out_csv_path: str | Path) -> pd.DataFrame:
    """Write model comparison metrics to CSV and return the DataFrame."""
    out_path = Path(out_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df