import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.hazards import classify_feature_type, extract_hazards


PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("outputs/reports")


def extract_top_features(model_path: Path, track: str, top_n: int = 25) -> pd.DataFrame:
    pipeline = joblib.load(model_path)
    vec = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    features = np.array(vec.get_feature_names_out())
    weights = clf.coef_[0]
    top_indices = np.argsort(weights)[::-1][:top_n]

    rows = []
    for rank, idx in enumerate(top_indices, start=1):
        term = str(features[idx])
        rows.append(
            {
                "track": track,
                "rank": rank,
                "ngram": term,
                "weight": round(float(weights[idx]), 4),
                "feature_category": classify_feature_type(term),
            }
        )
    return pd.DataFrame(rows)


def select_ten_flagged_examples(
    test_df: pd.DataFrame,
    precursor_probs: np.ndarray,
    raw_probs: np.ndarray,
    threshold: float,
) -> List[Dict[str, Any]]:
    scored = test_df.copy()
    scored["precursor_prob"] = precursor_probs
    scored["raw_prob"] = raw_probs
    flagged = scored[scored["precursor_prob"] >= threshold].copy()

    tp_pool = flagged[flagged["label"] == 1].sort_values("precursor_prob", ascending=False)
    top_tps = tp_pool.head(4).assign(selection_bucket="Top-Confidence True Positive")

    flagged["dist_to_cutoff"] = (flagged["precursor_prob"] - threshold).abs()
    used_docs = set(top_tps["DOCUMENT_NO"])
    borderline = (
        flagged[~flagged["DOCUMENT_NO"].isin(used_docs)]
        .sort_values("dist_to_cutoff", ascending=True)
        .head(3)
        .assign(selection_bucket="Borderline Threshold Flag")
    )
    used_docs.update(borderline["DOCUMENT_NO"])

    fp_pool = flagged[(flagged["label"] == 0) & (~flagged["DOCUMENT_NO"].isin(used_docs))].copy()
    fp_pool["is_code_00"] = (fp_pool["DEGREE_INJURY_CD"].astype(str) == "00").astype(int)
    high_fps = (
        fp_pool.sort_values(["is_code_00", "precursor_prob"], ascending=[False, False])
        .head(3)
        .assign(selection_bucket="High-Confidence False Positive / Uninjured Near-Miss")
    )

    combined = pd.concat([top_tps, borderline, high_fps], ignore_index=True).head(10)
    records: List[Dict[str, Any]] = []
    for idx, row in combined.iterrows():
        hazards = extract_hazards(row["NARRATIVE"])
        records.append(
            {
                "example_id": idx + 1,
                "selection_bucket": row["selection_bucket"],
                "document_no": str(row["DOCUMENT_NO"]),
                "precursor_prob": round(float(row["precursor_prob"]), 4),
                "raw_prob": round(float(row["raw_prob"]), 4),
                "actual_label": int(row["label"]),
                "degree_injury_cd": str(row["DEGREE_INJURY_CD"]),
                "degree_injury": str(row["DEGREE_INJURY"]),
                "detected_hazards": hazards,
                "narrative": str(row["NARRATIVE"]),
            }
        )
    return records


def write_flagged_markdown(examples: List[Dict[str, Any]], threshold: float, out_path: Path) -> None:
    lines = [
        "# 10 Flagged-Report Examples (Outcome-Masked Precursor Triage)",
        "",
        f"Operating threshold (validation Recall >= 0.85): `{threshold:.4f}`",
        "",
    ]
    for ex in examples:
        hazards_str = ", ".join(ex["detected_hazards"]) if ex["detected_hazards"] else "Unclassified / General Operational"
        verdict = "SIF (1)" if ex["actual_label"] == 1 else "Non-SIF (0)"
        lines.extend(
            [
                f"## Example {ex['example_id']} — {ex['selection_bucket']}",
                f"- **DOCUMENT_NO:** `{ex['document_no']}`",
                f"- **Precursor Probability:** `{ex['precursor_prob']:.4f}` (Raw model: `{ex['raw_prob']:.4f}`)",
                f"- **Actual Outcome:** `{verdict}` | Code `{ex['degree_injury_cd']}` ({ex['degree_injury']})",
                f"- **Physical Hazard Tags:** {hazards_str}",
                "",
                f"> {ex['narrative']}",
                "",
            ]
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_features = extract_top_features(MODELS_DIR / "baseline_raw.joblib", "raw", top_n=25)
    precursor_features = extract_top_features(MODELS_DIR / "baseline_precursor.joblib", "precursor", top_n=25)
    all_features = pd.concat([raw_features, precursor_features], ignore_index=True)
    all_features.to_csv(REPORTS_DIR / "top_hazard_features.csv", index=False)

    with open(REPORTS_DIR / "baseline_metrics.json", "r", encoding="utf-8") as handle:
        metrics = json.load(handle)

    threshold = float(metrics["tracks"]["precursor"]["tuned_high_recall"]["threshold"])
    test_df = pd.read_csv(
        PROCESSED_DIR / "test.csv",
        dtype={"DOCUMENT_NO": str, "DEGREE_INJURY_CD": str},
    )
    test_df["DEGREE_INJURY_CD"] = test_df["DEGREE_INJURY_CD"].astype(str).str.zfill(2)

    raw_model = joblib.load(MODELS_DIR / "baseline_raw.joblib")
    precursor_model = joblib.load(MODELS_DIR / "baseline_precursor.joblib")

    raw_probs = raw_model.predict_proba(test_df["NARRATIVE"].astype(str))[:, 1]
    precursor_probs = precursor_model.predict_proba(test_df["NARRATIVE_MASKED"].astype(str))[:, 1]

    examples = select_ten_flagged_examples(test_df, precursor_probs, raw_probs, threshold)
    write_flagged_markdown(examples, threshold, REPORTS_DIR / "flagged_examples.md")
    with open(REPORTS_DIR / "flagged_examples.json", "w", encoding="utf-8") as handle:
        json.dump(examples, handle, indent=2)

    leakage_raw = int((raw_features["feature_category"] == "outcome_leakage").sum())
    leakage_prec = int((precursor_features["feature_category"] == "outcome_leakage").sum())
    print(f"[analyze] Top-25 outcome leakage terms -> raw: {leakage_raw}/25 | precursor: {leakage_prec}/25")
    print(f"[analyze] Saved {len(examples)} flagged examples to {REPORTS_DIR / 'flagged_examples.md'}")


if __name__ == "__main__":
    main()
