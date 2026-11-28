export type VerdictStatus = "Pending" | "Confirmed SIF" | "False Alarm";
export type ModelTrack = "bert" | "precursor" | "raw";

export interface ThresholdEval {
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  alert_rate: number;
  flagged_count: number;
  confusion_matrix: number[][];
}

export interface BudgetRow {
  review_budget_pct: number;
  flagged_count: number;
  cutoff_probability: number;
  precision_at_k: number;
  recall_at_k: number;
  sifs_caught: number;
}

export interface CurvePoint {
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  alert_rate: number;
}

export interface TrackMetrics {
  track: string;
  text_column: string;
  pr_auc: number;
  roc_auc: number;
  val_selection: { val_precision: number; val_recall: number };
  default_threshold_0_50: ThresholdEval;
  tuned_high_recall: ThresholdEval;
  top_k_budgets: BudgetRow[];
  pr_curve_points: CurvePoint[];
}

export interface FeatureRow {
  track: string;
  rank: number;
  ngram: string;
  weight: number;
  feature_category: "outcome_leakage" | "physical_hazard" | "operational_context";
}

export interface FlaggedExample {
  example_id: number;
  selection_bucket: string;
  document_no: string;
  precursor_prob: number;
  raw_prob: number;
  actual_label: number;
  degree_injury_cd: string;
  degree_injury: string;
  detected_hazards: string[];
  narrative: string;
}

export interface OverviewResponse {
  ingest_summary: {
    raw_records: number;
    final_records: number;
    duplicates_removed: number;
    sif_positive_count: number;
    non_sif_count: number;
    sif_prevalence: number;
    code_00_no_injury_kept: number;
    splits: Record<string, { rows: number; sif_count: number }>;
  } | null;
  baseline_metrics: {
    model_family: string;
    target_recall_floor: number;
    dataset: {
      train_rows: number;
      val_rows: number;
      test_rows: number;
      test_sif_count: number;
      test_prevalence: number;
    };
    tracks: {
      raw: TrackMetrics;
      precursor: TrackMetrics;
    };
  } | null;
  bert_metrics: {
    model_family: string;
    tracks: Record<string, TrackMetrics>;
  } | null;
  top_features: {
    raw: FeatureRow[];
    precursor: FeatureRow[];
  };
  flagged_examples: FlaggedExample[];
  verdict_counts: Record<string, number>;
}

export interface IncidentItem {
  id: number;
  document_no: string;
  narrative: string;
  degree_injury_cd: string;
  degree_injury: string;
  actual_label: number;
  raw_prob: number;
  precursor_prob: number;
  bert_prob: number;
  hazards: string[];
  selection_bucket: string;
  status: VerdictStatus;
  updated_at: string;
}

export interface IncidentsResponse {
  items: IncidentItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface LiveScoreResponse {
  cleaned_narrative: string;
  masked_narrative: string;
  raw_prob: number;
  precursor_prob: number;
  bert_prob?: number;
  flagged_raw: boolean;
  flagged_precursor: boolean;
  flagged_bert?: boolean;
  detected_hazards: string[];
  top_raw_terms: { term: string; weight: number }[];
  top_precursor_terms: { term: string; weight: number }[];
}

export interface ThresholdAuditRecord {
  id: number;
  track: string;
  threshold: number;
  note: string;
  created_at: string;
}

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Request failed (${res.status})`);
  }
  return res.json();
}

export const fetchOverview = () => apiFetch<OverviewResponse>("/api/overview");

export const fetchIncidents = (params: {
  page: number;
  page_size: number;
  search: string;
  status: string;
  hazard: string;
  code_filter: string;
  track: ModelTrack;
  min_prob: number;
  sort_by: string;
  sort_dir: string;
}) => {
  const qs = new URLSearchParams({
    page: String(params.page),
    page_size: String(params.page_size),
    search: params.search,
    status: params.status,
    hazard: params.hazard,
    code_filter: params.code_filter,
    track: params.track,
    min_prob: String(params.min_prob),
    sort_by: params.sort_by,
    sort_dir: params.sort_dir,
  });
  return apiFetch<IncidentsResponse>(`/api/incidents?${qs.toString()}`);
};

export const patchVerdict = (id: number, status: VerdictStatus) =>
  apiFetch<{ id: number; status: VerdictStatus }>(`/api/incidents/${id}/verdict`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });

export const scoreSingleNarrative = (narrative: string, threshold: number) =>
  apiFetch<LiveScoreResponse>("/api/score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ narrative, threshold }),
  });

export const fetchThresholdAudits = () =>
  apiFetch<ThresholdAuditRecord[]>("/api/thresholds/audit");

export const saveThresholdAudit = (track: string, threshold: number, note: string) =>
  apiFetch<ThresholdAuditRecord>("/api/thresholds/audit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ track, threshold, note }),
  });

export const startBatchUpload = async (file: File) => {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/batch-score", { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text());
  return res.json() as Promise<{ job_id: string; total_rows: number; text_column: string }>;
};
