import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sqlmodel import Field, Session, SQLModel, create_engine, select

from src.hazards import extract_hazards


DEFAULT_DB_URL = f"sqlite:///{Path('backend/triage.db').resolve().as_posix()}"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DB_URL)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)


class TriageIncident(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    document_no: str = Field(index=True, unique=True)
    narrative: str
    degree_injury_cd: str
    degree_injury: str
    actual_label: int
    raw_prob: float
    precursor_prob: float
    bert_prob: float = Field(default=0.0)
    hazards_json: str = Field(default="[]")
    selection_bucket: str = Field(default="Test Queue")
    status: str = Field(default="Pending", index=True)
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ThresholdAudit(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    track: str
    threshold: float
    note: str = Field(default="")
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def init_db() -> None:
    SQLModel.metadata.create_all(engine)


def seed_incidents_if_empty(limit: int = 350) -> int:
    with Session(engine) as session:
        existing = session.exec(select(TriageIncident.id).limit(1)).first()
        if existing is not None:
            return 0

    test_path = Path("data/processed/test.csv")
    raw_model_path = Path("models/baseline_raw.joblib")
    prec_model_path = Path("models/baseline_precursor.joblib")
    flagged_path = Path("outputs/reports/flagged_examples.json")

    if not (test_path.exists() and raw_model_path.exists() and prec_model_path.exists()):
        return 0

    test_df = pd.read_csv(
        test_path,
        dtype={"DOCUMENT_NO": str, "DEGREE_INJURY_CD": str},
    )
    test_df["DEGREE_INJURY_CD"] = test_df["DEGREE_INJURY_CD"].astype(str).str.zfill(2)
    raw_model = joblib.load(raw_model_path)
    prec_model = joblib.load(prec_model_path)

    test_df["raw_prob"] = raw_model.predict_proba(test_df["NARRATIVE"].astype(str))[:, 1]
    test_df["precursor_prob"] = prec_model.predict_proba(test_df["NARRATIVE_MASKED"].astype(str))[:, 1]

    bert_dir = Path("models/bert_precursor")
    bert_probs = None
    if bert_dir.exists():
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            b_tok = AutoTokenizer.from_pretrained(bert_dir)
            b_model = AutoModelForSequenceClassification.from_pretrained(bert_dir).to(device)
            b_model.eval()
            print("[db] Pre-scoring seeded incidents with DistilBERT on", device)
        except Exception as e:
            print("[db] Could not initialize DistilBERT:", e)
            b_model = None
    else:
        b_model = None

    bucket_map = {}
    if flagged_path.exists():
        with open(flagged_path, "r", encoding="utf-8") as handle:
            for item in json.load(handle):
                bucket_map[str(item["document_no"])] = item["selection_bucket"]

    flagged_rows = test_df[test_df["DOCUMENT_NO"].astype(str).isin(bucket_map.keys())]
    high_risk = test_df.sort_values("precursor_prob", ascending=False).head(160)
    code_00 = test_df[test_df["DEGREE_INJURY_CD"].astype(str) == "00"].sort_values(
        "precursor_prob", ascending=False
    ).head(80)
    sample_rest = test_df.sample(n=min(120, len(test_df)), random_state=42)

    combined = (
        pd.concat([flagged_rows, high_risk, code_00, sample_rest], ignore_index=True)
        .drop_duplicates(subset=["DOCUMENT_NO"], keep="first")
        .head(limit)
    )

    if b_model is not None:
        try:
            masked_texts = [str(t) for t in combined["NARRATIVE_MASKED"].tolist()]
            with torch.no_grad():
                enc = b_tok(masked_texts, truncation=True, max_length=192, padding=True, return_tensors="pt")
                logits = b_model(enc["input_ids"].to(device), enc["attention_mask"].to(device)).logits
                bert_probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        except Exception as e:
            print("[db] DistilBERT batch inference error:", e)
            bert_probs = None

    records = []
    now = datetime.now(timezone.utc).isoformat()
    for idx, (_, row) in enumerate(combined.iterrows()):
        doc_no = str(row["DOCUMENT_NO"])
        hazards = extract_hazards(str(row["NARRATIVE"]))
        b_prob = round(float(bert_probs[idx]), 4) if bert_probs is not None else 0.0
        records.append(
            TriageIncident(
                document_no=doc_no,
                narrative=str(row["NARRATIVE"]),
                degree_injury_cd=str(row["DEGREE_INJURY_CD"]),
                degree_injury=str(row["DEGREE_INJURY"]),
                actual_label=int(row["label"]),
                raw_prob=round(float(row["raw_prob"]), 4),
                precursor_prob=round(float(row["precursor_prob"]), 4),
                bert_prob=b_prob,
                hazards_json=json.dumps(hazards),
                selection_bucket=bucket_map.get(doc_no, "Test Queue"),
                status="Pending",
                updated_at=now,
            )
        )

    with Session(engine) as session:
        session.add_all(records)
        session.commit()
    return len(records)
