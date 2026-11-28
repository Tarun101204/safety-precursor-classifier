import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("outputs/reports")
FIGURES_DIR = Path("outputs/figures")
TARGET_RECALL = 0.85


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=50000,
                    min_df=3,
                    sublinear_tf=True,
                    stop_words="english",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def select_high_recall_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_recall: float = TARGET_RECALL,
) -> Tuple[float, Dict[str, float]]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    valid_indices = np.where(recalls[:-1] >= min_recall)[0]
    if len(valid_indices) == 0:
        best_idx = int(np.argmax(recalls[:-1]))
    else:
        best_idx = int(valid_indices[np.argmax(precisions[valid_indices])])

    chosen_threshold = float(thresholds[best_idx])
    return chosen_threshold, {
        "val_precision": round(float(precisions[best_idx]), 4),
        "val_recall": round(float(recalls[best_idx]), 4),
    }


def evaluate_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "alert_rate": round(float(y_pred.mean()), 4),
        "flagged_count": int(y_pred.sum()),
        "confusion_matrix": cm,
    }


def evaluate_top_k_budgets(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fractions: List[float] = [0.01, 0.02, 0.05, 0.10],
) -> List[Dict[str, Any]]:
    n_total = len(y_true)
    total_pos = int(y_true.sum())
    order = np.argsort(-y_prob)
    sorted_labels = y_true[order]
    sorted_probs = y_prob[order]

    rows: List[Dict[str, Any]] = []
    for frac in fractions:
        k = max(1, int(round(n_total * frac)))
        caught = int(sorted_labels[:k].sum())
        rows.append(
            {
                "review_budget_pct": round(frac * 100, 1),
                "flagged_count": k,
                "cutoff_probability": round(float(sorted_probs[k - 1]), 4),
                "precision_at_k": round(caught / k, 4),
                "recall_at_k": round(caught / total_pos if total_pos else 0.0, 4),
                "sifs_caught": caught,
            }
        )
    return rows


def build_curve_points(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_points: int = 120,
) -> List[Dict[str, float]]:
    thresholds = np.linspace(0.02, 0.98, num_points)
    points: List[Dict[str, float]] = []
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        points.append(
            {
                "threshold": round(float(thr), 3),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "alert_rate": round(float(y_pred.mean()), 4),
            }
        )
    return points


def train_track(
    track_name: str,
    text_col: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[Pipeline, Dict[str, Any], np.ndarray]:
    pipeline = build_pipeline()
    pipeline.fit(train_df[text_col].astype(str), train_df["label"].values)

    val_prob = pipeline.predict_proba(val_df[text_col].astype(str))[:, 1]
    test_prob = pipeline.predict_proba(test_df[text_col].astype(str))[:, 1]
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    tuned_threshold, val_stats = select_high_recall_threshold(y_val, val_prob)
    default_eval = evaluate_at_threshold(y_test, test_prob, 0.50)
    tuned_eval = evaluate_at_threshold(y_test, test_prob, tuned_threshold)

    metrics = {
        "track": track_name,
        "text_column": text_col,
        "pr_auc": round(float(average_precision_score(y_test, test_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_prob)), 4),
        "val_selection": val_stats,
        "default_threshold_0_50": default_eval,
        "tuned_high_recall": tuned_eval,
        "top_k_budgets": evaluate_top_k_budgets(y_test, test_prob),
        "pr_curve_points": build_curve_points(y_test, test_prob),
    }

    joblib.dump(pipeline, MODELS_DIR / f"baseline_{track_name}.joblib")
    return pipeline, metrics, test_prob


def plot_pr_curves(
    y_test: np.ndarray,
    track_probs: Dict[str, Tuple[np.ndarray, Dict[str, Any]]],
    output_path: Path,
) -> None:
    plt.figure(figsize=(9, 6), dpi=140)
    colors = {"raw": "#38BDF8", "precursor": "#F97316"}
    labels = {
        "raw": "Raw Narrative (Outcome + Hazard)",
        "precursor": "Outcome-Masked (Pure Precursor)",
    }

    for name, (probs, meta) in track_probs.items():
        prec, rec, _ = precision_recall_curve(y_test, probs)
        plt.plot(
            rec,
            prec,
            color=colors[name],
            linewidth=2.2,
            label=f"{labels[name]} (PR-AUC={meta['pr_auc']:.3f})",
        )
        d = meta["default_threshold_0_50"]
        t = meta["tuned_high_recall"]
        plt.scatter(d["recall"], d["precision"], color=colors[name], marker="o", s=70, zorder=5)
        plt.annotate(
            f"{name} @0.50",
            (d["recall"], d["precision"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )
        plt.scatter(t["recall"], t["precision"], color=colors[name], marker="D", s=75, zorder=5)
        plt.annotate(
            f"{name} @{t['threshold']:.2f}",
            (t["recall"], t["precision"]),
            textcoords="offset points",
            xytext=(-18, -14),
            fontsize=8,
        )

    prevalence = float(y_test.mean())
    plt.axhline(prevalence, color="#94A3B8", linestyle="--", linewidth=1.2, label=f"Chance ({prevalence:.3f})")
    plt.axvline(TARGET_RECALL, color="#22C55E", linestyle=":", linewidth=1.3, label=f"Target Recall ({TARGET_RECALL:.2f})")
    plt.title("Precision-Recall Curve: Raw Narrative vs. Outcome-Masked Precursor Model")
    plt.xlabel("Recall (SIF Capture Rate)")
    plt.ylabel("Precision (Review Queue Purity)")
    plt.xlim(0.0, 1.02)
    plt.ylim(0.0, 1.02)
    plt.grid(alpha=0.25)
    plt.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv", dtype={"DOCUMENT_NO": str, "DEGREE_INJURY_CD": str}).fillna("")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv", dtype={"DOCUMENT_NO": str, "DEGREE_INJURY_CD": str}).fillna("")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv", dtype={"DOCUMENT_NO": str, "DEGREE_INJURY_CD": str}).fillna("")
    y_test = test_df["label"].values

    _, raw_metrics, raw_probs = train_track("raw", "NARRATIVE", train_df, val_df, test_df)
    _, prec_metrics, prec_probs = train_track("precursor", "NARRATIVE_MASKED", train_df, val_df, test_df)

    plot_pr_curves(
        y_test,
        {
            "raw": (raw_probs, raw_metrics),
            "precursor": (prec_probs, prec_metrics),
        },
        FIGURES_DIR / "pr_curve_baseline.png",
    )

    payload = {
        "model_family": "TF-IDF + Balanced LogisticRegression",
        "target_recall_floor": TARGET_RECALL,
        "dataset": {
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "test_sif_count": int(y_test.sum()),
            "test_prevalence": round(float(y_test.mean()), 5),
        },
        "tracks": {
            "raw": raw_metrics,
            "precursor": prec_metrics,
        },
    }

    with open(REPORTS_DIR / "baseline_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    for name in ["raw", "precursor"]:
        m = payload["tracks"][name]
        d = m["default_threshold_0_50"]
        t = m["tuned_high_recall"]
        print(f"\n[baseline:{name}] PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f}")
        print(
            f"  Default @0.50   -> P={d['precision']:.4f}, R={d['recall']:.4f}, "
            f"F1={d['f1']:.4f}, AlertRate={d['alert_rate']*100:.1f}%, CM={d['confusion_matrix']}"
        )
        print(
            f"  Tuned   @{t['threshold']:.4f} -> P={t['precision']:.4f}, R={t['recall']:.4f}, "
            f"F1={t['f1']:.4f}, AlertRate={t['alert_rate']*100:.1f}%, CM={t['confusion_matrix']}"
        )


if __name__ == "__main__":
    main()
