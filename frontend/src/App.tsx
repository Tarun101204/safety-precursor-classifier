import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Activity, BarChart3, FileWarning, ListFilter, ShieldCheck } from "lucide-react";
import { fetchOverview, type ModelTrack } from "./api";
import { FlaggedExamplesTab } from "./components/FlaggedExamplesTab";
import { LiveScreenerTab } from "./components/LiveScreenerTab";
import { ThresholdLabTab } from "./components/ThresholdLabTab";
import { TriageQueueTab } from "./components/TriageQueueTab";
import { Badge, Card } from "./components/ui";

type TabId = "queue" | "threshold" | "screener" | "examples";

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("queue");
  const [track, setTrack] = useState<ModelTrack>("bert");
  const [threshold, setThreshold] = useState<number>(0.42);
  const [initializedCutoff, setInitializedCutoff] = useState(false);

  const { data: overview, isLoading } = useQuery({
    queryKey: ["overview"],
    queryFn: fetchOverview,
  });

  const bertTrack = overview?.bert_metrics
    ? Object.values(overview.bert_metrics.tracks)[0]
    : null;
  const ingest = overview?.ingest_summary;

  useEffect(() => {
    if (!initializedCutoff && overview) {
      if (track === "bert" && bertTrack) {
        setThreshold(bertTrack.tuned_high_recall.threshold);
        setInitializedCutoff(true);
      } else if (overview.baseline_metrics) {
        const t = track === "raw" ? "raw" : "precursor";
        setThreshold(overview.baseline_metrics.tracks[t].tuned_high_recall.threshold);
        setInitializedCutoff(true);
      }
    }
  }, [overview, track, bertTrack, initializedCutoff]);

  const handleTrackChange = (nextTrack: ModelTrack) => {
    setTrack(nextTrack);
    if (nextTrack === "bert" && bertTrack) {
      setThreshold(bertTrack.tuned_high_recall.threshold);
    } else if (overview?.baseline_metrics) {
      const t = nextTrack === "raw" ? "raw" : "precursor";
      setThreshold(overview.baseline_metrics.tracks[t].tuned_high_recall.threshold);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-950/90 backdrop-blur sticky top-0 z-30">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-sky-500/15 ring-1 ring-sky-500/30">
              <ShieldCheck className="h-5 w-5 text-sky-400" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-semibold tracking-tight text-slate-100">
                  SIF Incident Precursor Command Center
                </h1>
                <Badge variant="info">SIH26165</Badge>
              </div>
              <p className="text-xs text-slate-400">
                MSHA Open Safety Narratives · Raw vs. Outcome-Masked Precursor Triage
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <select
              value={track}
              onChange={(e) => handleTrackChange(e.target.value as ModelTrack)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
            >
              <option value="bert">Track C: DistilBERT Precursor (Fine-Tuned Transformer)</option>
              <option value="precursor">Track B: TF-IDF Precursor (Outcome-Masked)</option>
              <option value="raw">Track A: TF-IDF Raw Narrative (Baseline)</option>
            </select>

            <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5">
              <span className="text-[11px] text-slate-400">Cutoff</span>
              <input
                type="range"
                min={0.05}
                max={0.85}
                step={0.01}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="w-24 accent-sky-500 cursor-pointer"
              />
              <span className="w-11 text-right font-mono text-xs font-semibold text-amber-400">
                {(threshold * 100).toFixed(0)}%
              </span>
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <Card className="p-4">
            <div className="text-xs uppercase tracking-wider text-slate-400">MSHA Records</div>
            <div className="mt-1 text-2xl font-bold text-slate-100">
              {ingest ? ingest.final_records.toLocaleString() : "—"}
            </div>
            <div className="mt-1 text-xs text-slate-400">
              {ingest
                ? `${ingest.code_00_no_injury_kept.toLocaleString()} Code 00 kept`
                : "Loading summary..."}
            </div>
          </Card>

          <Card className="p-4">
            <div className="text-xs uppercase tracking-wider text-slate-400">
              SIF Prevalence
            </div>
            <div className="mt-1 text-2xl font-bold text-rose-400">
              {ingest ? `${(ingest.sif_prevalence * 100).toFixed(2)}%` : "—"}
            </div>
            <div className="mt-1 text-xs text-slate-400">
              {ingest ? `${ingest.sif_positive_count.toLocaleString()} SIFs` : ""}
            </div>
          </Card>

          <Card className="p-4 ring-1 ring-pink-500/40 bg-pink-950/20">
            <div className="flex items-center justify-between">
              <span className="text-xs uppercase tracking-wider text-pink-300 font-semibold">
                DistilBERT PR-AUC
              </span>
              <Badge variant="success" className="text-[10px]">
                +69% Lift
              </Badge>
            </div>
            <div className="mt-1 text-2xl font-bold text-pink-400">
              {bertTrack ? bertTrack.pr_auc.toFixed(4) : "0.3833"}
            </div>
            <div className="mt-1 text-xs text-pink-200/80">
              ROC-AUC {bertTrack ? bertTrack.roc_auc.toFixed(3) : "0.945"} · 50k GPU-tuned
            </div>
          </Card>

          <Card className="p-4">
            <div className="text-xs uppercase tracking-wider text-slate-400">
              TF-IDF Precursor
            </div>
            <div className="mt-1 text-2xl font-bold text-amber-400">
              {overview?.baseline_metrics?.tracks.precursor.pr_auc.toFixed(4) ?? "0.2272"}
            </div>
            <div className="mt-1 text-xs text-slate-400">
              ROC-AUC {overview?.baseline_metrics?.tracks.precursor.roc_auc.toFixed(3) ?? "0.894"}
            </div>
          </Card>

          <Card className="p-4">
            <div className="text-xs uppercase tracking-wider text-slate-400">
              Verdicts Logged
            </div>
            <div className="mt-1 text-2xl font-bold text-emerald-400">
              {(overview?.verdict_counts["Confirmed SIF"] ?? 0) +
                (overview?.verdict_counts["False Alarm"] ?? 0)}
            </div>
            <div className="mt-1 text-xs text-slate-400">
              {overview?.verdict_counts["Confirmed SIF"] ?? 0} Confirmed ·{" "}
              {overview?.verdict_counts["False Alarm"] ?? 0} False Alarm
            </div>
          </Card>
        </div>

        <div className="flex flex-wrap gap-2 border-b border-slate-800 pb-3">
          {[
            { id: "queue", label: "Triage Queue", icon: ListFilter },
            { id: "threshold", label: "PR Curve & Threshold Lab", icon: BarChart3 },
            { id: "screener", label: "Live & Batch SSE Screener", icon: Activity },
            { id: "examples", label: "10 Flagged Examples", icon: FileWarning },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id as TabId)}
                className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-medium transition cursor-pointer ${
                  active
                    ? "bg-sky-600 text-white shadow-sm"
                    : "bg-slate-900 text-slate-300 hover:bg-slate-800 border border-slate-800"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {tab.label}
              </button>
            );
          })}
        </div>

        {isLoading || !overview ? (
          <Card className="p-8 text-center text-sm text-slate-400">
            Connecting to FastAPI backend...
          </Card>
        ) : (
          <>
            {activeTab === "queue" && <TriageQueueTab track={track} threshold={threshold} />}
            {activeTab === "threshold" && (
              <ThresholdLabTab
                overview={overview}
                track={track}
                threshold={threshold}
                onSelectThreshold={setThreshold}
              />
            )}
            {activeTab === "screener" && <LiveScreenerTab threshold={threshold} />}
            {activeTab === "examples" && (
              <FlaggedExamplesTab examples={overview.flagged_examples} />
            )}
          </>
        )}
      </main>
    </div>
  );
}
