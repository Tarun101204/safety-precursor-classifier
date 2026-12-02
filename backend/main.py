import asyncio
import csv
import io
import json
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterable, Dict, List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlmodel import Session, col, func, select

from backend.db import ThresholdAudit, TriageIncident, engine, init_db, seed_incidents_if_empty
from src.hazards import clean_narrative, extract_hazards, mask_outcome_terms


MODELS_DIR = Path("models")
REPORTS_DIR = Path("outputs/reports")
VALID_VERDICTS = {"Pending", "Confirmed SIF", "False Alarm"}
BATCH_JOBS: Dict[str, List[str]] = {}
MODEL_CACHE: Dict[str, Any] = {}


def load_models() -> Dict[str, Any]:
    if "raw" not in MODEL_CACHE and (MODELS_DIR / "baseline_raw.joblib").exists():
        MODEL_CACHE["raw"] = joblib.load(MODELS_DIR / "baseline_raw.joblib")
    if "precursor" not in MODEL_CACHE and (MODELS_DIR / "baseline_precursor.joblib").exists():
        MODEL_CACHE["precursor"] = joblib.load(MODELS_DIR / "baseline_precursor.joblib")
    bert_source: Optional[str] = None
    if (MODELS_DIR / "bert_precursor").exists():
        bert_source = str(MODELS_DIR / "bert_precursor")
    elif os.getenv("HF_MODEL_ID", "").strip():
        bert_source = os.getenv("HF_MODEL_ID", "").strip()

    if "bert" not in MODEL_CACHE and bert_source:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            b_tok = AutoTokenizer.from_pretrained(bert_source)
            b_mod = AutoModelForSequenceClassification.from_pretrained(bert_source).to(dev)
            b_mod.eval()
            MODEL_CACHE["bert"] = (b_tok, b_mod, dev)
        except Exception as e:
            print("[main] Could not load DistilBERT for live scoring:", e)
    return MODEL_CACHE


def read_json_if_exists(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    load_models()
    seed_incidents_if_empty()
    yield


app = FastAPI(title="SIF Precursor Screening API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ScoreRequest(BaseModel):
    narrative: str
    threshold: float = 0.50


class VerdictUpdate(BaseModel):
    status: str


class ThresholdAuditCreate(BaseModel):
    track: str
    threshold: float
    note: str = ""


@app.get("/api/health")
def health() -> Dict[str, Any]:
    models = load_models()
    return {
        "status": "ok",
        "models_loaded": list(models.keys()),
        "reports_ready": (REPORTS_DIR / "baseline_metrics.json").exists(),
    }


@app.get("/api/overview")
def overview() -> Dict[str, Any]:
    ingest_summary = read_json_if_exists(REPORTS_DIR / "ingest_summary.json")
    baseline_metrics = read_json_if_exists(REPORTS_DIR / "baseline_metrics.json")
    bert_metrics = read_json_if_exists(REPORTS_DIR / "bert_metrics.json")
    flagged_examples = read_json_if_exists(REPORTS_DIR / "flagged_examples.json") or []

    features_path = REPORTS_DIR / "top_hazard_features.csv"
    top_features: Dict[str, List[Dict[str, Any]]] = {"raw": [], "precursor": []}
    if features_path.exists():
        feat_df = pd.read_csv(features_path)
        for track in ["raw", "precursor"]:
            top_features[track] = feat_df[feat_df["track"] == track].to_dict(orient="records")

    with Session(engine) as session:
        counts_rows = session.exec(
            select(TriageIncident.status, func.count(TriageIncident.id)).group_by(TriageIncident.status)
        ).all()
        status_counts = {status: count for status, count in counts_rows}

    return {
        "ingest_summary": ingest_summary,
        "baseline_metrics": baseline_metrics,
        "bert_metrics": bert_metrics,
        "top_features": top_features,
        "flagged_examples": flagged_examples,
        "verdict_counts": status_counts,
    }


@app.get("/api/incidents")
def list_incidents(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=15, ge=5, le=100),
    search: str = Query(default=""),
    status: str = Query(default="ALL"),
    hazard: str = Query(default="ALL"),
    code_filter: str = Query(default="ALL"),
    track: str = Query(default="precursor"),
    min_prob: float = Query(default=0.0, ge=0.0, le=1.0),
    sort_by: str = Query(default="precursor_prob"),
    sort_dir: str = Query(default="desc"),
) -> Dict[str, Any]:
    if track == "bert":
        prob_col = TriageIncident.bert_prob
    elif track == "raw":
        prob_col = TriageIncident.raw_prob
    else:
        prob_col = TriageIncident.precursor_prob

    stmt = select(TriageIncident).where(prob_col >= min_prob)

    if status != "ALL":
        stmt = stmt.where(TriageIncident.status == status)
    if hazard != "ALL":
        stmt = stmt.where(col(TriageIncident.hazards_json).contains(hazard))
    if code_filter == "00_ONLY":
        stmt = stmt.where(TriageIncident.degree_injury_cd == "00")
    elif code_filter == "SIF_ONLY":
        stmt = stmt.where(TriageIncident.actual_label == 1)
    if search.strip():
        q = search.strip()
        stmt = stmt.where(
            col(TriageIncident.narrative).contains(q) | col(TriageIncident.document_no).contains(q)
        )

    sort_map = {
        "bert_prob": TriageIncident.bert_prob,
        "precursor_prob": TriageIncident.precursor_prob,
        "raw_prob": TriageIncident.raw_prob,
        "document_no": TriageIncident.document_no,
        "degree_injury_cd": TriageIncident.degree_injury_cd,
        "status": TriageIncident.status,
    }
    order_col = sort_map.get(sort_by, prob_col)
    stmt = stmt.order_by(order_col.desc() if sort_dir == "desc" else order_col.asc())

    with Session(engine) as session:
        all_filtered = session.exec(stmt).all()
        total = len(all_filtered)
        start = (page - 1) * page_size
        items = all_filtered[start : start + page_size]

    serialized = [
        {
            "id": item.id,
            "document_no": item.document_no,
            "narrative": item.narrative,
            "degree_injury_cd": item.degree_injury_cd,
            "degree_injury": item.degree_injury,
            "actual_label": item.actual_label,
            "raw_prob": item.raw_prob,
            "precursor_prob": item.precursor_prob,
            "bert_prob": item.bert_prob,
            "hazards": json.loads(item.hazards_json),
            "selection_bucket": item.selection_bucket,
            "status": item.status,
            "updated_at": item.updated_at,
        }
        for item in items
    ]
    return {
        "items": serialized,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
    }


@app.patch("/api/incidents/{incident_id}/verdict")
def update_verdict(incident_id: int, payload: VerdictUpdate) -> Dict[str, Any]:
    if payload.status not in VALID_VERDICTS:
        raise HTTPException(status_code=400, detail=f"Status must be one of {sorted(VALID_VERDICTS)}")
    with Session(engine) as session:
        incident = session.get(TriageIncident, incident_id)
        if incident is None:
            raise HTTPException(status_code=404, detail="Incident not found")
        incident.status = payload.status
        incident.updated_at = datetime.now(timezone.utc).isoformat()
        session.add(incident)
        session.commit()
        session.refresh(incident)
        return {
            "id": incident.id,
            "document_no": incident.document_no,
            "status": incident.status,
            "updated_at": incident.updated_at,
        }


def extract_top_contributing_terms(pipeline: Any, text: str, top_k: int = 8) -> List[Dict[str, Any]]:
    vec = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    matrix = vec.transform([text])
    indices = matrix.nonzero()[1]
    names = vec.get_feature_names_out()
    coefs = clf.coef_[0]
    scored_terms = []
    for idx in indices:
        weight = float(coefs[idx])
        if weight > 0:
            scored_terms.append({"term": str(names[idx]), "weight": round(weight, 3)})
    scored_terms.sort(key=lambda item: item["weight"], reverse=True)
    return scored_terms[:top_k]


@app.post("/api/score")
def score_single(payload: ScoreRequest) -> Dict[str, Any]:
    models = load_models()
    if "raw" not in models or "precursor" not in models:
        raise HTTPException(status_code=503, detail="Models are not trained yet.")

    cleaned = clean_narrative(payload.narrative)
    if len(cleaned) < 5:
        raise HTTPException(status_code=400, detail="Narrative is too short.")

    masked = mask_outcome_terms(cleaned)
    raw_prob = float(models["raw"].predict_proba([cleaned])[0][1])
    prec_prob = float(models["precursor"].predict_proba([masked])[0][1])

    bert_prob = None
    if "bert" in models:
        try:
            import torch
            b_tok, b_model, b_dev = models["bert"]
            with torch.no_grad():
                enc = b_tok([masked], truncation=True, max_length=192, padding=True, return_tensors="pt")
                logits = b_model(enc["input_ids"].to(b_dev), enc["attention_mask"].to(b_dev)).logits
                bert_prob = float(torch.softmax(logits, dim=-1)[0, 1].cpu().item())
        except Exception as e:
            print("[score] BERT scoring error:", e)

    return {
        "cleaned_narrative": cleaned,
        "masked_narrative": masked,
        "raw_prob": round(raw_prob, 4),
        "precursor_prob": round(prec_prob, 4),
        "bert_prob": round(bert_prob, 4) if bert_prob is not None else None,
        "flagged_raw": raw_prob >= payload.threshold,
        "flagged_precursor": prec_prob >= payload.threshold,
        "flagged_bert": (bert_prob >= payload.threshold) if bert_prob is not None else None,
        "detected_hazards": extract_hazards(cleaned),
        "top_raw_terms": extract_top_contributing_terms(models["raw"], cleaned),
        "top_precursor_terms": extract_top_contributing_terms(models["precursor"], masked),
    }


@app.get("/api/thresholds/audit")
def list_threshold_audits() -> List[ThresholdAudit]:
    with Session(engine) as session:
        return list(session.exec(select(ThresholdAudit).order_by(ThresholdAudit.id.desc()).limit(25)).all())


@app.post("/api/thresholds/audit")
def create_threshold_audit(payload: ThresholdAuditCreate) -> ThresholdAudit:
    record = ThresholdAudit(
        track=payload.track,
        threshold=round(payload.threshold, 4),
        note=payload.note.strip(),
    )
    with Session(engine) as session:
        session.add(record)
        session.commit()
        session.refresh(record)
        return record


@app.post("/api/batch-score")
async def create_batch_job(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw_bytes = await file.read()
    text = raw_bytes.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise HTTPException(status_code=400, detail="Empty CSV file.")

    candidate_cols = ["NARRATIVE", "narrative", "Description", "description", "text"]
    text_col = next((c for c in candidate_cols if c in reader.fieldnames), reader.fieldnames[0])
    narratives = [clean_narrative(row.get(text_col, "")) for row in reader]
    narratives = [n for n in narratives if len(n) >= 10][:2000]
    if not narratives:
        raise HTTPException(status_code=400, detail="No valid narratives found in CSV.")

    job_id = uuid.uuid4().hex[:12]
    BATCH_JOBS[job_id] = narratives
    return {"job_id": job_id, "total_rows": len(narratives), "text_column": text_col}


@app.get("/api/batch-score/{job_id}/stream", response_class=EventSourceResponse)
async def stream_batch_job(
    job_id: str,
    threshold: float = Query(default=0.50, ge=0.05, le=0.95),
) -> AsyncIterable[ServerSentEvent]:
    narratives = BATCH_JOBS.get(job_id)
    if narratives is None:
        raise HTTPException(status_code=404, detail="Batch job not found.")

    models = load_models()
    raw_model = models["raw"]
    prec_model = models["precursor"]
    total = len(narratives)
    chunk_size = max(10, min(50, total // 10 or 10))
    scored_results: List[Dict[str, Any]] = []

    for start in range(0, total, chunk_size):
        chunk = narratives[start : start + chunk_size]
        masked_chunk = [mask_outcome_terms(item) for item in chunk]
        raw_probs = raw_model.predict_proba(chunk)[:, 1]
        prec_probs = prec_model.predict_proba(masked_chunk)[:, 1]

        for idx, text in enumerate(chunk):
            p_prec = float(prec_probs[idx])
            p_raw = float(raw_probs[idx])
            scored_results.append(
                {
                    "row_index": start + idx + 1,
                    "precursor_prob": round(p_prec, 4),
                    "raw_prob": round(p_raw, 4),
                    "flagged": p_prec >= threshold,
                    "hazards": extract_hazards(text),
                    "narrative": text[:260],
                }
            )

        processed = min(total, start + len(chunk))
        flagged_so_far = sum(1 for item in scored_results if item["flagged"])
        yield ServerSentEvent(
            event="progress",
            data=json.dumps(
                {
                    "processed": processed,
                    "total": total,
                    "percent": round((processed / total) * 100, 1),
                    "flagged_count": flagged_so_far,
                }
            ),
        )
        await asyncio.sleep(0.05)

    scored_results.sort(key=lambda item: item["precursor_prob"], reverse=True)
    yield ServerSentEvent(
        event="complete",
        data=json.dumps(
            {
                "total": total,
                "flagged_count": sum(1 for item in scored_results if item["flagged"]),
                "top_results": scored_results[:50],
            }
        ),
    )
    BATCH_JOBS.pop(job_id, None)


@app.middleware("http")
async def disable_html_cache(request, call_next):
    response = await call_next(request)
    if request.url.path in {"/", "/index.html"}:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return response


DIST_DIR = Path("frontend/dist")
if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="frontend")
