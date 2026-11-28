import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BookmarkCheck } from "lucide-react";
import {
  fetchThresholdAudits,
  saveThresholdAudit,
  type ModelTrack,
  type OverviewResponse,
} from "../api";
import { Badge, Button, Card } from "./ui";

export function ThresholdLabTab({
  overview,
  track,
  threshold,
  onSelectThreshold,
}: {
  overview: OverviewResponse;
  track: ModelTrack;
  threshold: number;
  onSelectThreshold: (next: number) => void;
}) {
  const queryClient = useQueryClient();
  const [note, setNote] = useState("Faculty demo calibration");
  const baseline = overview.baseline_metrics;
  const bert = overview.bert_metrics;
  const bertTrack = bert ? Object.values(bert.tracks)[0] : null;
  const activeMetrics =
    track === "bert"
      ? (bertTrack ?? baseline?.tracks.precursor)
      : (baseline?.tracks[track] ?? baseline?.tracks.precursor);

  const { data: audits } = useQuery({
    queryKey: ["threshold-audits"],
    queryFn: fetchThresholdAudits,
  });

  const auditMutation = useMutation({
    mutationFn: () => saveThresholdAudit(track, threshold, note),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["threshold-audits"] }),
  });

  if (!baseline || !activeMetrics) {
    return (
      <Card className="p-6 text-sm text-slate-400">
        Run <code>python -m src.train_baseline</code> to generate Precision-Recall metrics.
      </Card>
    );
  }

  const combinedCurve = activeMetrics.pr_curve_points.map((pt, idx) => ({
    threshold: pt.threshold,
    recall: Number((pt.recall * 100).toFixed(1)),
    precursor_precision: Number(
      ((baseline.tracks.precursor.pr_curve_points[idx]?.precision ?? 0) * 100).toFixed(1)
    ),
    raw_precision: Number(
      ((baseline.tracks.raw.pr_curve_points[idx]?.precision ?? 0) * 100).toFixed(1)
    ),
    bert_precision: bertTrack
      ? Number(((bertTrack.pr_curve_points[idx]?.precision ?? 0) * 100).toFixed(1))
      : undefined,
    alert_rate: Number((pt.alert_rate * 100).toFixed(1)),
  }));

  const currentPoint = activeMetrics.pr_curve_points.reduce((best, item) =>
    Math.abs(item.threshold - threshold) < Math.abs(best.threshold - threshold) ? item : best
  );

  return (
    <div className="space-y-6">
      <Card className="p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Model Benchmark Comparison (40,934 Held-Out Test Reports · 1.33% SIF)
            </h3>
            <p className="text-xs text-slate-400">
              Side-by-side comparison across TF-IDF Raw, Outcome-Masked Precursor, and DistilBERT.
            </p>
          </div>
          <Badge variant={bertTrack ? "success" : "warning"}>
            {bertTrack ? `${bert?.model_family} Active` : "DistilBERT Pending"}
          </Badge>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-4">Model</th>
                <th className="py-2 pr-4">PR-AUC</th>
                <th className="py-2 pr-4">ROC-AUC</th>
                <th className="py-2 pr-4">Default @0.50 (P / R)</th>
                <th className="py-2 pr-4">Tuned Recall ≥ 0.85 (Thr / P / R / Alert)</th>
                <th className="py-2">Top-5% Recall</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {[
                { label: "TF-IDF + LR (Raw Narrative)", m: baseline.tracks.raw },
                { label: "TF-IDF + LR (Outcome-Masked Precursor)", m: baseline.tracks.precursor },
                ...(bertTrack
                  ? [{ label: `${bert?.model_family} (${bertTrack.track})`, m: bertTrack }]
                  : []),
              ].map(({ label, m }) => (
                <tr key={label}>
                  <td className="py-2.5 pr-4 font-medium text-slate-200">{label}</td>
                  <td className="py-2.5 pr-4 font-mono text-sky-300">{m.pr_auc.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 font-mono text-slate-300">{m.roc_auc.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 font-mono text-slate-300">
                    {(m.default_threshold_0_50.precision * 100).toFixed(1)}% /{" "}
                    {(m.default_threshold_0_50.recall * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-emerald-300">
                    {m.tuned_high_recall.threshold.toFixed(3)} /{" "}
                    {(m.tuned_high_recall.precision * 100).toFixed(1)}% /{" "}
                    {(m.tuned_high_recall.recall * 100).toFixed(1)}% /{" "}
                    {(m.tuned_high_recall.alert_rate * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 font-mono text-amber-300">
                    {((m.top_k_budgets.find((b) => b.review_budget_pct === 5)?.recall_at_k ?? 0) * 100).toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <Card className="p-5 lg:col-span-2">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Interactive Threshold Trade-off (Click Any Point to Update Triage Cutoff)
              </h3>
              <p className="text-xs text-slate-400">
                Compare Raw Narrative (PR-AUC {baseline.tracks.raw.pr_auc}) vs Outcome-Masked
                Precursor (PR-AUC {baseline.tracks.precursor.pr_auc}) across thresholds.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <Badge variant="warning">
                Cutoff {(threshold * 100).toFixed(1)}%
              </Badge>
              <Badge variant="info">
                Recall {(currentPoint.recall * 100).toFixed(1)}% | Precision{" "}
                {(currentPoint.precision * 100).toFixed(1)}%
              </Badge>
            </div>
          </div>

          <div className="h-80 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={combinedCurve}
                onClick={(state) => {
                  const payload = state?.activePayload?.[0]?.payload;
                  if (payload && typeof payload.threshold === "number") {
                    onSelectThreshold(payload.threshold);
                  }
                }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="threshold"
                  stroke="#94a3b8"
                  fontSize={11}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                />
                <YAxis stroke="#94a3b8" fontSize={11} unit="%" domain={[0, 100]} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                  formatter={(value: number, name: string) => [`${value}%`, name]}
                  labelFormatter={(lbl) => `Probability Threshold: ${(Number(lbl) * 100).toFixed(1)}%`}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <ReferenceLine
                  x={currentPoint.threshold}
                  stroke="#facc15"
                  strokeDasharray="4 4"
                />
                <Line
                  type="monotone"
                  dataKey="recall"
                  name="SIF Recall (%)"
                  stroke="#22c55e"
                  strokeWidth={2.2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="raw_precision"
                  name="Raw Precision (%)"
                  stroke="#38bdf8"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="precursor_precision"
                  name="Precursor Precision (%)"
                  stroke="#f97316"
                  strokeWidth={2}
                  dot={false}
                />
                {bertTrack && (
                  <Line
                    type="monotone"
                    dataKey="bert_precision"
                    name="DistilBERT Precision (%)"
                    stroke="#ec4899"
                    strokeWidth={2.2}
                    dot={false}
                  />
                )}
                <Line
                  type="monotone"
                  dataKey="alert_rate"
                  name="Queue Alert Rate (%)"
                  stroke="#a855f7"
                  strokeDasharray="4 2"
                  strokeWidth={1.8}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-800 pt-3">
            <input
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder="Audit note for saving threshold..."
              className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100"
            />
            <Button
              variant="primary"
              onClick={() => auditMutation.mutate()}
              disabled={auditMutation.isPending}
            >
              <BookmarkCheck className="h-3.5 w-3.5" /> Save Cutoff to Audit Log
            </Button>
          </div>
        </Card>

        <Card className="p-5 flex flex-col justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Review Budget (Precision@Top-K)
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              At 1.33% SIF prevalence, Recall ≥ 0.85 flags ~16% of reports. Top-K budgeting shows
              what happens when safety teams only have capacity to inspect the riskiest 1%–10%.
            </p>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2">Top Queue</th>
                    <th className="py-2">Precision</th>
                    <th className="py-2">SIF Caught</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {activeMetrics.top_k_budgets.map((row) => (
                    <tr
                      key={row.review_budget_pct}
                      onClick={() => onSelectThreshold(row.cutoff_probability)}
                      className="cursor-pointer hover:bg-slate-800/50"
                      title="Click to apply this Top-K cutoff"
                    >
                      <td className="py-2 font-medium text-slate-200">
                        Top {row.review_budget_pct}% ({row.flagged_count})
                      </td>
                      <td className="py-2 text-sky-300">
                        {(row.precision_at_k * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 text-emerald-300">
                        {(row.recall_at_k * 100).toFixed(1)}% ({row.sifs_caught})
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="mt-5 border-t border-slate-800 pt-3">
            <div className="mb-2 text-xs font-medium text-slate-300">Recent Threshold Audits</div>
            <div className="max-h-32 space-y-1.5 overflow-y-auto text-xs text-slate-400">
              {(audits ?? []).length === 0 ? (
                <span>No saved audits yet.</span>
              ) : (
                audits?.slice(0, 5).map((a) => (
                  <div key={a.id} className="flex items-center justify-between gap-2">
                    <span className="truncate">
                      <Badge variant="default" className="mr-1.5">
                        {a.track}
                      </Badge>
                      {(a.threshold * 100).toFixed(1)}% — {a.note || "Manual update"}
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {(["raw", "precursor"] as const).map((t) => (
          <Card key={t} className="p-5">
            <div className="mb-3 flex items-center justify-between">
              <h4 className="text-sm font-semibold text-slate-100">
                {t === "raw"
                  ? "Raw Model Top Positive Terms (Outcome Leakage Audit)"
                  : "Outcome-Masked Model Top Positive Terms (Precursor Signals)"}
              </h4>
              <Badge variant={t === "raw" ? "danger" : "success"}>
                {overview.top_features[t].filter((f) => f.feature_category === "outcome_leakage").length}
                /25 Leakage
              </Badge>
            </div>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
              {overview.top_features[t].slice(0, 15).map((feat) => (
                <div
                  key={`${t}-${feat.rank}`}
                  className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-2.5 py-1.5 text-xs"
                >
                  <span className="truncate font-mono text-slate-200">{feat.ngram}</span>
                  <Badge
                    variant={
                      feat.feature_category === "outcome_leakage"
                        ? "danger"
                        : feat.feature_category === "physical_hazard"
                          ? "info"
                          : "default"
                    }
                    className="ml-1.5 text-[10px]"
                  >
                    {feat.weight.toFixed(1)}
                  </Badge>
                </div>
              ))}
            </div>
          </Card>
        ))}
      </div>
    </div>
  );
}
