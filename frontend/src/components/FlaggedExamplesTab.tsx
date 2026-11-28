import type { FlaggedExample } from "../api";
import { Badge, Card } from "./ui";

export function FlaggedExamplesTab({ examples }: { examples: FlaggedExample[] }) {
  return (
    <div className="space-y-4">
      <Card className="p-4 text-xs text-slate-300 leading-relaxed">
        <strong className="text-slate-100">SIH26165 Deliverable — 10 Flagged-Report Audit:</strong>{" "}
        These 10 held-out test records mix top-confidence True Positives, borderline threshold cases
        near the high-recall cutoff, and high-confidence False Positives (including Code{" "}
        <code>00</code> uninjured near-misses where a high-energy hazard occurred without injury).
      </Card>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {examples.map((ex) => (
          <Card key={ex.example_id} className="p-4 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="font-mono text-xs text-slate-400">
                  #{ex.example_id} · Doc {ex.document_no}
                </span>
                <Badge variant={ex.actual_label === 1 ? "danger" : "info"}>
                  Code {ex.degree_injury_cd} ({ex.actual_label === 1 ? "SIF" : "Non-SIF"})
                </Badge>
              </div>
              <Badge variant="warning">
                Precursor {(ex.precursor_prob * 100).toFixed(1)}%
              </Badge>
            </div>

            <div className="text-xs font-medium text-sky-300">{ex.selection_bucket}</div>

            <p className="rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs leading-relaxed text-slate-200">
              {ex.narrative}
            </p>

            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
              <span>Outcome: {ex.degree_injury}</span>
              <div className="flex flex-wrap gap-1">
                {ex.detected_hazards.length > 0 ? (
                  ex.detected_hazards.map((h) => (
                    <Badge key={h} variant="info" className="text-[10px]">
                      {h.split(" / ")[0]}
                    </Badge>
                  ))
                ) : (
                  <Badge className="text-[10px]">General Operational</Badge>
                )}
              </div>
            </div>
          </Card>
        ))}
      </div>
    </div>
  );
}
