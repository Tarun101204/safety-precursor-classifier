# Research Paper Source Dossier (For Google NotebookLM)

Upload this document into NotebookLM as your primary grounded source so every section, table, equation, and claim matches your exact codebase and experimental results without hallucinated numbers.

---

## 1. Project Identity & Core Thesis
- **Title Idea:** *SIF Incident-Report Classification Using Outcome-Masked Transformers*
- **Problem Statement:** SIH 2026 — SIH26165 (*SIF Incident-Report Classification*).
- **Core Problem:** Safety committees receive thousands of incident/near-miss narratives, where only ~1.33% involve Serious Injuries or Fatalities (SIFs). Standard text classifiers cheat by memorizing post-incident outcome terms (`fatal`, `died`, `amputated`) rather than physical hazard precursors (`roof fall`, `pinning`, `entangled`, `explosion`).
- **Key Contributions:**
  1. **Large-Scale Real Dataset + Near-Miss Retention:** 272,887 deduplicated U.S. MSHA records, explicitly retaining **30,484 Code `00` (`ACCIDENT ONLY`)** non-injury reports instead of dropping them.
  2. **Outcome-Masked Precursor Ablation:** Regex masking of post-incident fatality, disability, medical, and investigation terms reduces Top-25 outcome leakage in linear weights from **`16/25` → `0/25`**.
  3. **Transformer Recovery:** Class-weighted `distilbert-base-uncased` fine-tuned on masked narratives raises PR-AUC by **+68.7%** (`0.2272` → `0.3833`, ROC-AUC `0.9448`) and cuts manual review alert rate in half (`21.9%` → `10.6%`) at ~85% recall.
  4. **Operational Triage System:** Combines validation-calibrated `Recall >= 0.85` thresholding, `Precision@Top-K` review budgeting, physical hazard taxonomy tagging, and a FastAPI + React 19 + SQLModel review dashboard.

---

## 2. Dataset & Preprocessing Facts (`src/ingest.py`)
- **Source:** U.S. Mine Safety and Health Administration (MSHA) `Accidents.zip` (`Accidents.txt`, pipe-delimited `|`, `latin-1`).
- **Filtering & Deduplication:**
  - Raw records loaded: **276,013**
  - After dropping invalid codes (`?`, empty) and narratives `< 20` chars: **274,473**
  - Exact normalized narrative duplicates removed: **1,586**
  - Final corpus: **272,887** records
- **Label Mapping:**
  - Positive (`label = 1`, SIF): `DEGREE_INJURY_CD` in `{"01", "02"}` (`01` Fatality: `1,223` raw; `02` Permanent Total/Partial Disability: `2,491` raw) → **3,623 positives (`1.33%`)** after cleaning/dedup.
  - Negative (`label = 0`, Non-SIF): All other valid codes (**269,264**, `98.67%`), explicitly keeping **30,484 Code `00` (`ACCIDENT ONLY`)** records.
- **Stratified 70/15/15 Splits (`random_state=42`):**
  - `train.csv`: **191,020** rows (`2,536` SIFs, `1.33%`)
  - `val.csv`: **40,933** rows (`543` SIFs, `1.33%`)
  - `test.csv`: **40,934** rows (`544` SIFs, `1.33%`)

---

## 3. Modeling & Imbalance Handling
- **Why Accuracy Fails:** Majority-class baseline achieves **98.67% accuracy** with **0% SIF recall**. Therefore evaluation focuses on **PR-AUC** (chance baseline = `0.0133`), **ROC-AUC**, **Precision**, **Recall**, **F1**, and **Precision@Top-K**.
- **TF-IDF + Linear Baseline (`src/train_baseline.py`):**
  - `TfidfVectorizer(ngram_range=(1, 2), max_features=50000, min_df=3, sublinear_tf=True, stop_words="english")`
  - `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)`
  - Track A (`raw`): trained on `NARRATIVE`.
  - Track B (`precursor`): trained on `NARRATIVE_MASKED`.
- **Outcome Masking (`src/hazards.py`):**
  - Masks fatality terms (`fatal*`, `died`, `death`, `dead`, `deceased`, `kill*`, `coroner`, `autopsy`, `morgue`, `pronounced`, `doa`, `succumbed`, `expired`, `passed away`, `drowned`, `electrocuted`), disability/medical terms (`amputated`, `amputation`, `severed`, `paralyzed`, `hernia`, `fingertip`, `knuckle`, `partial`, `groin`, `abdomen`, `abdominal`, `umbilical`, `stomach`, `toes`, `diagnosed`), response terms (`airlifted`, `medevac`, `hospitalized`, `icu`, `cpr`), and reporting terms (`victim`, `investigation`, `injur*`).
- **DistilBERT Fine-Tuning (`src/train_bert.py`):**
  - Model: `distilbert-base-uncased` on `NARRATIVE_MASKED` (Track B).
  - Hardware: NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM), AMP FP16, `max_len=192`, `batch_size=64`, `lr=2e-5`, 2 epochs (~195.7s).
  - Training sample: All `2,536` SIF positives + `47,464` sampled negatives (`50,000` total); evaluated on full unmodified `40,933` val and `40,934` test splits (`1.33%` prevalence).
  - Weighted Cross-Entropy Loss (`weight=[1.0, N_neg / N_pos]`).
- **Threshold Selection:** Select $\tau^*$ on `val.csv` maximizing Precision subject to $\text{Recall}_{\text{val}}(\tau) \ge 0.85$.

---

## 4. Verified Experimental Results (`test.csv`: 40,934 Reports, 544 SIFs)

| Model & Track | PR-AUC | ROC-AUC | Default @0.50 (P / R / F1 / Alert) | Tuned Recall≥0.85 (Thr / P / R / F1 / Alert) | Confusion Matrix @Tuned `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + LR (`raw`)** | 0.4094 | 0.9344 | 0.1867 / 0.6544 / 0.2905 / 4.7% | `0.1954` / 0.0821 / 0.8603 / 0.1500 / 13.9% | `[[35160, 5230], [76, 468]]` |
| **TF-IDF + LR (`precursor`)** | 0.2272 | 0.8938 | 0.1292 / 0.5533 / 0.2095 / 5.7% | `0.1473` / 0.0513 / 0.8456 / 0.0967 / 21.9% | `[[31876, 8514], [84, 460]]` |
| **DistilBERT (`precursor`)** | **0.3833** | **0.9448** | 0.1209 / 0.8199 / 0.2107 / 9.0% | `0.4224` / **0.1068** / **0.8529** / **0.1898** / **10.6%** | `[[36508, 3882], [80, 464]]` |

### Top-K Review Budget Performance
- **TF-IDF Precursor:** Top 1% (`409` reports): P=31.78%, R=23.90% (130 caught) | Top 5% (`2,047`): P=14.26%, R=53.68% (292) | Top 10% (`4,093`): P=9.04%, R=68.01% (370).
- **DistilBERT Precursor:** Top 1% (`409` reports): P=46.45%, R=34.93% (190 caught) | Top 5% (`2,047`): P=17.93%, R=67.46% (367) | Top 10% (`4,093`): P=11.19%, R=84.19% (458).

---

## 5. Feature Leakage Audit & Qualitative Examples (`src/analyze.py`)
- **Top-25 Positive Linear Weights:**
  - `raw` contains **16/25 outcome leakage terms** (e.g., `amputated` +18.80, `amputation` +17.91, `hernia` +16.69, `fatal` +14.03, `death` +11.28, `fatally` +11.10, `victim` +10.53, `died` +8.63).
  - `precursor` contains **0/25 outcome leakage terms**, surfacing physical hazard words (`crushed` +7.80, `entangled` +6.99, `pinning` +6.91, `explosion` +6.52, `engulfed` +6.01, `highwall` +5.84).
- **Noteworthy Flagged Examples (`flagged_examples.md`):**
  - True Positives (`precursor_prob > 0.99`): waterline alignment pinch (`220170260023`), load shifting in wire-rope rigging (`220173390025`), rotary airlock cleanout contact (`220003620014`).
  - Code `00` Uninjured Near-Misses flagged as high risk:
    - `220090260064` (Code `00` Accident Only, precursor score `0.9323`): *"A blasting accident occurred when the 2500 Hitachi shovel contacted an undented primer in an area that had been shot. This accident resulted in no injury to anyone."*
    - `220113000027` (Code `00` Accident Only, precursor score `0.8870`): *"Electrical fire in mill motor control center. Cause unknown, pending investigation. No injuries."*

---

## 6. Limitations to State Honestly in the Paper
1. `class_weight="balanced"` and training negative subsampling shift raw output probabilities upward; post-hoc calibration (Platt/isotonic) is needed if calibrated absolute probabilities are desired.
2. MSHA Code `02` combines life-altering disabilities with partial distal finger-tip injuries, leaving anatomical vocabulary (`tip`, `fingers`) correlated with `label=1`.
3. Stratified random splits assume stationary reporting phrasing; temporal validation (train on older years, test on recent years) is left for future work.
