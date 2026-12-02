---
title: SIF Precursor Screening Command Center
emoji: 🛡️
colorFrom: blue
colorTo: slate
sdk: docker
app_port: 7860
---

# SIF Incident-Report Classification & Precursor Triage (SIH 2026 — SIH26165)

An end-to-end supervised NLP pipeline and interactive triage dashboard for surfacing hidden **Serious Injury or Fatality (SIF)** precursors in workplace incident narratives from the official U.S. MSHA Accident, Injuries and Illnesses dataset.

---

## Core Engineering Design

1. **Dual-Track Modeling (Raw vs. Outcome-Masked Precursor):**
   - **Track A (`raw`):** TF-IDF (`1–2` n-grams) + class-balanced Logistic Regression trained on full MSHA narratives.
   - **Track B (`precursor`):** Same pipeline trained on outcome-masked narratives (stripping post-incident fatality/disability terms like `fatal`, `died`, `coroner`, `amputated`) so the classifier learns **physical hazard precursors** instead of cheating on post-hoc outcome vocabulary.
2. **Retention of Code `00` (`ACCIDENT ONLY`):**
   - Keeps `DEGREE_INJURY_CD = "00"` (non-injury accidents such as uninjured roof falls, electrical fires, and blasting near-misses) in the negative class (`0`), enabling audit of high-risk uninjured SIF precursors.
3. **High-Recall Thresholding + Alert-Budget Metrics:**
   - Selects the validation threshold maximizing Precision subject to `Recall >= 0.85`, paired with `Precision@Top-K` (`1%`, `2%`, `5%`, `10%`) to expose real review-queue workload under `1.33%` SIF prevalence.
4. **Dynamic Full-Stack Dashboard:**
   - **Frontend:** React 19 + TypeScript + Vite + Tailwind CSS + TanStack Table & Query + Recharts.
   - **Backend:** FastAPI + Native SSE (`EventSourceResponse`) + SQLModel (`SQLite` locally, Postgres-compatible via `DATABASE_URL`).

---

## Directory Layout

```text
├── backend/
│   ├── __init__.py
│   ├── db.py                 # SQLModel schema & seeded test-queue database
│   └── main.py               # FastAPI REST + Native SSE endpoints + static UI serving
├── data/
│   ├── raw/                  # Downloaded MSHA Accidents.zip / Accidents.txt
│   └── processed/            # Deduplicated stratified train.csv, val.csv, test.csv
├── frontend/                 # React 19 + TypeScript + Tailwind + Recharts + TanStack
├── models/                   # Serialized joblib / transformer artifacts
├── outputs/
│   ├── figures/              # pr_curve_baseline.png
│   └── reports/              # baseline_metrics.json, top_hazard_features.csv, flagged_examples.md
├── src/
│   ├── __init__.py
│   ├── hazards.py            # Shared cleaning, outcome-masking, and hazard taxonomy
│   ├── ingest.py             # MSHA download, filtering, deduplication, 70/15/15 split
│   ├── train_baseline.py     # Dual-track TF-IDF + LR training, thresholding, PR curves
│   ├── analyze.py            # Top-25 leakage audit + 10 flagged-report examples
│   └── train_bert.py         # Optional DistilBERT/BERT GPU fine-tuning script
├── requirements.txt
├── requirements-bert.txt
└── README.md
```

---

## Sequential CLI Pipeline

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Data Ingestion & Preprocessing
```bash
python -m src.ingest
```

### 3. Train Baseline & Outcome-Masked Models
```bash
python -m src.train_baseline
```

### 4. Generate Feature Leakage Audit & 10 Flagged Examples
```bash
python -m src.analyze
```

### 5. Optional Transformer Upgrade (Requires PyTorch + Transformers)
```bash
pip install -r requirements-bert.txt
python -m src.train_bert --model-name distilbert-base-uncased --mode precursor --epochs 2
```

---

## Empirical Results (MSHA Held-Out Test Set: 40,934 Reports | 1.33% SIF Prevalence)

| Model Track | PR-AUC | ROC-AUC | Default @0.50 (P / R / F1) | Tuned Recall≥0.85 (Thr / P / R / Alert Rate) | Leakage in Top-25 Features |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Track A: TF-IDF + LR (`raw`)** | **0.4094** | **0.9344** | 0.1867 / 0.6544 / 0.2905 | `0.1954` / 0.0821 / 0.8603 / 13.9% | 16 / 25 |
| **Track B: TF-IDF + LR (`precursor`)** | **0.2272** | **0.8938** | 0.1292 / 0.5533 / 0.2095 | `0.1473` / 0.0513 / 0.8456 / 21.9% | **0 / 25** |
| **DistilBERT (`precursor`, RTX 5050)** | **0.3833** | **0.9448** | 0.1209 / 0.8199 / 0.2107 | `0.4224` / **0.1068** / **0.8529** / **10.6%** | *Transformer* |

---

## Launch Dynamic Dashboard

### Production Single-Port Mode (FastAPI + Built React App)
```bash
cd frontend && npm install && npm run build && cd ..
uvicorn backend.main:app --host 127.0.0.1 --port 8001
```
Open: `http://localhost:8001`

### Development Hot-Reload Mode
```bash
uvicorn backend.main:app --reload --port 8001
cd frontend && npm run dev
```
Open: `http://localhost:5173`
