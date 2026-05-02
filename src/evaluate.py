"""
Standardised evaluation metrics for all recommenders.

Implements:
  - compute_rmse
  - compute_mae
  - precision_at_k
  - recall_at_k
  - coverage
  - generate_comparison_plot  (saves bar chart to reports/figures/)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Set

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

REPORTS_DIR = Path(__file__).parent.parent / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


# ---------------------------------------------------------------------------
# Scalar metrics
# ---------------------------------------------------------------------------

def compute_rmse(predictions: List[float], actuals: List[float]) -> float:
    """Root Mean Squared Error."""
    p = np.array(predictions, dtype=float)
    a = np.array(actuals, dtype=float)
    return float(np.sqrt(np.mean((p - a) ** 2)))


def compute_mae(predictions: List[float], actuals: List[float]) -> float:
    """Mean Absolute Error."""
    p = np.array(predictions, dtype=float)
    a = np.array(actuals, dtype=float)
    return float(np.mean(np.abs(p - a)))


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------

def precision_at_k(
    recommendations: List[int],
    ground_truth: Set[int],
    k: int = 10,
) -> float:
    """
    Fraction of top-k recommended items that are relevant.

    Parameters
    ----------
    recommendations : ordered list of recommended item ids
    ground_truth    : set of relevant item ids for this user
    k               : cutoff
    """
    top_k = recommendations[:k]
    hits = sum(1 for item in top_k if item in ground_truth)
    return hits / k if k > 0 else 0.0


def recall_at_k(
    recommendations: List[int],
    ground_truth: Set[int],
    k: int = 10,
) -> float:
    """
    Fraction of relevant items that appear in the top-k recommendations.
    """
    if not ground_truth:
        return 0.0
    top_k = recommendations[:k]
    hits = sum(1 for item in top_k if item in ground_truth)
    return hits / len(ground_truth)


def coverage(recommendations: List[List[int]], total_items: int) -> float:
    """
    Fraction of the item catalogue that appears in at least one recommendation list.
    """
    recommended_items: Set[int] = set()
    for rec_list in recommendations:
        recommended_items.update(rec_list)
    return len(recommended_items) / total_items if total_items > 0 else 0.0


# ---------------------------------------------------------------------------
# Comparison plot
# ---------------------------------------------------------------------------

def generate_comparison_plot(
    metrics: Dict[str, Dict[str, float]],
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """
    Generate a grouped bar chart comparing RMSE and MAE across all models.

    Parameters
    ----------
    metrics : dict like
        {
            "User-Based CF": {"rmse": 1.05, "mae": 0.83},
            "Item-Based CF": {"rmse": 1.01, "mae": 0.80},
            "SVD":           {"rmse": 0.91, "mae": 0.72},
        }
    """
    figures_dir.mkdir(parents=True, exist_ok=True)

    model_names = list(metrics.keys())
    rmse_vals = [metrics[m].get("rmse", 0) for m in model_names]
    mae_vals  = [metrics[m].get("mae", 0)  for m in model_names]

    x = np.arange(len(model_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, rmse_vals, width, label="RMSE",
                   color=sns.color_palette("muted")[0], edgecolor="white")
    bars2 = ax.bar(x + width / 2, mae_vals,  width, label="MAE",
                   color=sns.color_palette("muted")[1], edgecolor="white")

    ax.set_xlabel("Model")
    ax.set_ylabel("Error")
    ax.set_title("Model Comparison — RMSE and MAE")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.legend()
    ax.set_ylim(0, max(rmse_vals + mae_vals) * 1.25)

    for bar in bars1:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{bar.get_height():.3f}",
            ha="center", va="bottom", fontsize=9,
        )
    for bar in bars2:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{bar.get_height():.3f}",
            ha="center", va="bottom", fontsize=9,
        )

    plt.tight_layout()
    out = figures_dir / "model_comparison.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved comparison plot → {out}")


def load_and_plot_from_json(
    json_path: Path = REPORTS_DIR / "model_comparison.json",
) -> None:
    """Read model_comparison.json and regenerate the comparison chart."""
    with open(json_path) as f:
        data = json.load(f)

    metrics = {}
    name_map = {
        "user_based_cf": "User-Based CF",
        "item_based_cf": "Item-Based CF",
        "svd": "SVD",
    }
    for key, display in name_map.items():
        if key in data and data[key].get("rmse") is not None:
            metrics[display] = {
                "rmse": data[key]["rmse"],
                "mae":  data[key].get("mae", 0),
            }

    if metrics:
        generate_comparison_plot(metrics)
