import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Activity, FileUp, Sparkles } from "lucide-react";
import { scoreSingleNarrative, startBatchUpload, type LiveScoreResponse } from "../api";
import { Badge, Button, Card } from "./ui";

const PRESET_NARRATIVES = [
  {
    label: "Loader Pinch (High-Energy Precursor)",
    text: "The screen plant was being attached to a front-end loader in preparation of being moved into the pit. The victim was proceeding to hook them together when the equipment moved unexpectedly, pinning the worker against the loader bucket.",
  },
  {
    label: "Code 00 Roof Fall (Uninjured Near-Miss)",
    text: "A fall of roof was discovered by midnight shift foreman. The fall covered a rock miner stored in an adjacent entry measuring 50 feet long by 14 feet wide by 6 feet high. No workers were in the entry at the time.",
  },
  {
    label: "Routine Strain / Hernia",
    text: "Employee was moving a battery cell on the bench, pulled on the strap, and reported mild groin pain later diagnosed as a hernia.",
  },
];

interface BatchTopResult {
  row_index: number;
  precursor_prob: number;
  raw_prob: number;
  flagged: boolean;
  hazards: string[];
  narrative: string;
}

export function LiveScreenerTab({ threshold }: { threshold: number }) {
  const [narrative, setNarrative] = useState(PRESET_NARRATIVES[0].text);
  const [result, setResult] = useState<LiveScoreResponse | null>(null);

  const [sseProgress, setSseProgress] = useState<{
    processed: number;
    total: number;
    percent: number;
    flagged_count: number;
  } | null>(null);
  const [batchResults, setBatchResults] = useState<BatchTopResult[]>([]);
  const [batchBusy, setBatchBusy] = useState(false);

  const scoreMutation = useMutation({
    mutationFn: () => scoreSingleNarrative(narrative, threshold),
    onSuccess: (data) => setResult(data),
  });

  const handleFileUpload = async (file: File | undefined) => {
    if (!file) return;
    setBatchBusy(true);
    setBatchResults([]);
    setSseProgress({ processed: 0, total: 0, percent: 0, flagged_count: 0 });
    try {
      const { job_id } = await startBatchUpload(file);
      const source = new EventSource(
        `/api/batch-score/${job_id}/stream?threshold=${threshold}`
      );
      source.addEventListener("progress", (event) => {
        setSseProgress(JSON.parse((event as MessageEvent).data));
      });
      source.addEventListener("complete", (event) => {
        const payload = JSON.parse((event as MessageEvent).data);
        setBatchResults(payload.top_results || []);
        setBatchBusy(false);
        source.close();
      });
      source.onerror = () => {
        setBatchBusy(false);
        source.close();
      };
    } catch {
      setBatchBusy(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
      <Card className="p-5 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Single Narrative Dual-Track Screener
            </h3>
            <p className="text-xs text-slate-400">
              Compares Raw score vs Outcome-Masked Precursor score with physical hazard extraction.
            </p>
          </div>
          <Sparkles className="h-4 w-4 text-sky-400" />
        </div>

        <div className="flex flex-wrap gap-2">
          {PRESET_NARRATIVES.map((preset) => (
            <Button
              key={preset.label}
              variant="outline"
              onClick={() => setNarrative(preset.text)}
            >
              {preset.label}
            </Button>
          ))}
        </div>

        <textarea
          rows={5}
          value={narrative}
          onChange={(e) => setNarrative(e.target.value)}
          className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 text-xs leading-relaxed text-slate-100 focus:border-sky-500 focus:outline-none"
          placeholder="Paste workplace incident or near-miss narrative..."
        />

        <Button
          variant="primary"
          onClick={() => scoreMutation.mutate()}
          disabled={scoreMutation.isPending || narrative.trim().length < 5}
        >
          <Activity className="h-3.5 w-3.5" />
          {scoreMutation.isPending ? "Scoring..." : "Run Dual-Model Screening"}
        </Button>

        {result && (
          <div className="space-y-4 border-t border-slate-800 pt-4">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
              <div className="rounded-lg border border-pink-500/40 bg-pink-950/20 p-3">
                <div className="text-[10px] uppercase font-semibold text-pink-300">DistilBERT Score</div>
                <div className="mt-1 flex items-center gap-1.5">
                  <span className="text-lg font-bold text-pink-400">
                    {result.bert_prob !== undefined && result.bert_prob !== null
                      ? `${(result.bert_prob * 100).toFixed(1)}%`
                      : "—"}
                  </span>
                  {result.flagged_bert !== undefined && (
                    <Badge variant={result.flagged_bert ? "danger" : "success"} className="text-[10px]">
                      {result.flagged_bert ? "FLAGGED" : "CLEAR"}
                    </Badge>
                  )}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950 p-3">
                <div className="text-[10px] uppercase text-slate-400">TF-IDF Precursor</div>
                <div className="mt-1 flex items-center gap-1.5">
                  <span className="text-lg font-bold text-amber-400">
                    {(result.precursor_prob * 100).toFixed(1)}%
                  </span>
                  <Badge variant={result.flagged_precursor ? "danger" : "success"} className="text-[10px]">
                    {result.flagged_precursor ? "FLAGGED" : "CLEAR"}
                  </Badge>
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950 p-3">
                <div className="text-[10px] uppercase text-slate-400">TF-IDF Raw</div>
                <div className="mt-1 flex items-center gap-1.5">
                  <span className="text-lg font-bold text-sky-400">
                    {(result.raw_prob * 100).toFixed(1)}%
                  </span>
                  <Badge variant={result.flagged_raw ? "danger" : "success"} className="text-[10px]">
                    {result.flagged_raw ? "FLAGGED" : "CLEAR"}
                  </Badge>
                </div>
              </div>
            </div>

            <div>
              <div className="mb-1 text-xs font-medium text-slate-400">Detected Hazards</div>
              <div className="flex flex-wrap gap-1.5">
                {result.detected_hazards.length > 0 ? (
                  result.detected_hazards.map((h) => (
                    <Badge key={h} variant="info">
                      {h}
                    </Badge>
                  ))
                ) : (
                  <Badge>No explicit hazard group matched</Badge>
                )}
              </div>
            </div>

            <div>
              <div className="mb-1 text-xs font-medium text-slate-400">
                Top Precursor N-Gram Signals
              </div>
              <div className="flex flex-wrap gap-1.5">
                {result.top_precursor_terms.map((t) => (
                  <Badge key={t.term} variant="warning">
                    {t.term} (+{t.weight})
                  </Badge>
                ))}
              </div>
            </div>
          </div>
        )}
      </Card>

      <Card className="p-5 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Bulk CSV Shift-Log Triage (FastAPI Native SSE)
            </h3>
            <p className="text-xs text-slate-400">
              Upload any CSV containing a <code>NARRATIVE</code> or <code>Description</code> column
              to stream real-time scoring progress.
            </p>
          </div>
          <FileUp className="h-4 w-4 text-emerald-400" />
        </div>

        <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/70 p-6 text-center hover:border-sky-500 transition">
          <FileUp className="mb-2 h-6 w-6 text-slate-400" />
          <span className="text-xs font-medium text-slate-200">
            Click to upload incident CSV (max 2,000 rows per batch)
          </span>
          <input
            type="file"
            accept=".csv"
            className="hidden"
            onChange={(e) => handleFileUpload(e.target.files?.[0])}
          />
        </label>

        {sseProgress && (
          <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950 p-3">
            <div className="flex justify-between text-xs text-slate-300">
              <span>
                {batchBusy ? "Streaming SSE scores..." : "Batch complete"} ({sseProgress.processed}
                /{sseProgress.total})
              </span>
              <span className="text-amber-400">
                Flagged: {sseProgress.flagged_count} ({sseProgress.percent}%)
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full bg-sky-500 transition-all"
                style={{ width: `${sseProgress.percent}%` }}
              />
            </div>
          </div>
        )}

        {batchResults.length > 0 && (
          <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
            {batchResults.slice(0, 15).map((item) => (
              <div
                key={item.row_index}
                className="rounded-lg border border-slate-800 bg-slate-950/80 p-3 text-xs"
              >
                <div className="mb-1 flex items-center justify-between">
                  <span className="font-mono text-slate-400">Row #{item.row_index}</span>
                  <div className="flex items-center gap-1.5">
                    <Badge variant={item.flagged ? "danger" : "default"}>
                      Precursor {(item.precursor_prob * 100).toFixed(1)}%
                    </Badge>
                    <Badge variant="info">Raw {(item.raw_prob * 100).toFixed(1)}%</Badge>
                  </div>
                </div>
                <p className="text-slate-300 line-clamp-2">{item.narrative}</p>
              </div>
            ))}
          </div>
        )}
      </Card>
    </div>
  );
}
