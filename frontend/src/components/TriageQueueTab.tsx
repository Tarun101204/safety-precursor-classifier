import { useEffect, useMemo, useState } from "react";
import {
  useMutation,
  useQuery,
  useQueryClient,
  keepPreviousData,
} from "@tanstack/react-query";
import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  useReactTable,
} from "@tanstack/react-table";
import { ArrowUpDown, CheckCircle2, ChevronLeft, ChevronRight, Search, ShieldAlert, XCircle } from "lucide-react";
import {
  fetchIncidents,
  patchVerdict,
  type IncidentItem,
  type IncidentsResponse,
  type ModelTrack,
  type VerdictStatus,
} from "../api";
import { Badge, Button, Card, Drawer } from "./ui";

const columnHelper = createColumnHelper<IncidentItem>();

const HAZARD_OPTIONS = [
  "ALL",
  "Struck-By / Falling Object",
  "Caught-In / Machinery & Pinch",
  "Mobile Equipment & Haulage",
  "Electrical & Arc Energy",
  "Fall From Height",
  "Fire / Explosion / Gas",
];

function verdictVariant(status: VerdictStatus) {
  if (status === "Confirmed SIF") return "danger";
  if (status === "False Alarm") return "success";
  return "warning";
}

export function TriageQueueTab({
  track,
  threshold,
}: {
  track: ModelTrack;
  threshold: number;
}) {
  const queryClient = useQueryClient();

  const initialParams = useMemo(() => new URLSearchParams(window.location.search), []);
  const [page, setPage] = useState(Number(initialParams.get("page") || "1"));
  const [search, setSearch] = useState(initialParams.get("search") || "");
  const [status, setStatus] = useState(initialParams.get("status") || "ALL");
  const [hazard, setHazard] = useState(initialParams.get("hazard") || "ALL");
  const [codeFilter, setCodeFilter] = useState(initialParams.get("code") || "ALL");
  const [onlyFlagged, setOnlyFlagged] = useState(initialParams.get("flagged") !== "false");
  const [sortBy, setSortBy] = useState(
    track === "bert" ? "bert_prob" : track === "precursor" ? "precursor_prob" : "raw_prob"
  );
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [selected, setSelected] = useState<IncidentItem | null>(null);

  useEffect(() => {
    setSortBy(
      track === "bert" ? "bert_prob" : track === "precursor" ? "precursor_prob" : "raw_prob"
    );
  }, [track]);

  useEffect(() => {
    const qs = new URLSearchParams(window.location.search);
    qs.set("page", String(page));
    qs.set("status", status);
    qs.set("hazard", hazard);
    qs.set("code", codeFilter);
    qs.set("flagged", String(onlyFlagged));
    if (search) qs.set("search", search);
    else qs.delete("search");
    window.history.replaceState(null, "", `?${qs.toString()}`);
  }, [page, search, status, hazard, codeFilter, onlyFlagged]);

  const queryParams = {
    page,
    page_size: 12,
    search,
    status,
    hazard,
    code_filter: codeFilter,
    track,
    min_prob: onlyFlagged ? threshold : 0,
    sort_by: sortBy,
    sort_dir: sortDir,
  };

  const { data, isLoading, isFetching } = useQuery({
    queryKey: ["incidents", queryParams],
    queryFn: () => fetchIncidents(queryParams),
    placeholderData: keepPreviousData,
  });

  const verdictMutation = useMutation({
    mutationFn: ({ id, nextStatus }: { id: number; nextStatus: VerdictStatus }) =>
      patchVerdict(id, nextStatus),
    onMutate: async ({ id, nextStatus }) => {
      await queryClient.cancelQueries({ queryKey: ["incidents"] });
      const prev = queryClient.getQueryData<IncidentsResponse>(["incidents", queryParams]);
      if (prev) {
        queryClient.setQueryData<IncidentsResponse>(["incidents", queryParams], {
          ...prev,
          items: prev.items.map((row) => (row.id === id ? { ...row, status: nextStatus } : row)),
        });
      }
      if (selected && selected.id === id) {
        setSelected({ ...selected, status: nextStatus });
      }
      return { prev };
    },
    onError: (_err, _vars, ctx) => {
      if (ctx?.prev) {
        queryClient.setQueryData(["incidents", queryParams], ctx.prev);
      }
    },
    onSettled: () => {
      queryClient.invalidateQueries({ queryKey: ["incidents"] });
      queryClient.invalidateQueries({ queryKey: ["overview"] });
    },
  });

  const columns = useMemo(
    () => [
      columnHelper.accessor("document_no", {
        header: "Doc #",
        cell: (info) => (
          <span className="font-mono text-xs text-slate-300">{info.getValue()}</span>
        ),
      }),
      columnHelper.accessor(
        (row) => (track === "bert" ? row.bert_prob : track === "precursor" ? row.precursor_prob : row.raw_prob),
        {
          id: "score",
          header: () => (
            <button
              className="inline-flex items-center gap-1 hover:text-white cursor-pointer"
              onClick={() => setSortDir((d) => (d === "desc" ? "asc" : "desc"))}
            >
              {track === "bert"
                ? "DistilBERT Risk"
                : track === "precursor"
                  ? "Precursor Risk"
                  : "Raw Risk"}
              <ArrowUpDown className="h-3.5 w-3.5" />
            </button>
          ),
          cell: (info) => {
            const val = info.getValue() as number;
            const variant = val >= 0.7 ? "danger" : val >= threshold ? "warning" : "default";
            return <Badge variant={variant}>{(val * 100).toFixed(1)}%</Badge>;
          },
        }
      ),
      columnHelper.accessor("degree_injury_cd", {
        header: "MSHA Code",
        cell: (info) => {
          const row = info.row.original;
          const isSif = row.actual_label === 1;
          const isCode00 = row.degree_injury_cd === "00";
          return (
            <div className="flex items-center gap-1.5">
              <Badge variant={isSif ? "danger" : isCode00 ? "info" : "default"}>
                {row.degree_injury_cd}
              </Badge>
              <span className="hidden xl:inline text-xs text-slate-400 truncate max-w-36">
                {row.degree_injury}
              </span>
            </div>
          );
        },
      }),
      columnHelper.accessor("hazards", {
        header: "Physical Hazards",
        cell: (info) => {
          const tags = info.getValue();
          if (tags.length === 0) {
            return <span className="text-xs text-slate-500">General Operational</span>;
          }
          return (
            <div className="flex flex-wrap gap-1">
              {tags.slice(0, 2).map((tag) => (
                <Badge key={tag} variant="info" className="text-[11px]">
                  {tag.split(" / ")[0]}
                </Badge>
              ))}
            </div>
          );
        },
      }),
      columnHelper.accessor("narrative", {
        header: "Incident Narrative",
        cell: (info) => (
          <p className="line-clamp-2 max-w-md text-xs text-slate-300 leading-relaxed">
            {info.getValue()}
          </p>
        ),
      }),
      columnHelper.accessor("status", {
        header: "Reviewer Verdict",
        cell: (info) => (
          <Badge variant={verdictVariant(info.getValue())}>{info.getValue()}</Badge>
        ),
      }),
      columnHelper.display({
        id: "actions",
        header: "Quick Triage",
        cell: (info) => {
          const row = info.row.original;
          return (
            <div
              className="flex items-center gap-1"
              onClick={(e) => e.stopPropagation()}
            >
              <Button
                variant="ghost"
                title="Confirm SIF"
                onClick={() =>
                  verdictMutation.mutate({ id: row.id, nextStatus: "Confirmed SIF" })
                }
              >
                <ShieldAlert className="h-3.5 w-3.5 text-rose-400" />
              </Button>
              <Button
                variant="ghost"
                title="Mark False Alarm"
                onClick={() =>
                  verdictMutation.mutate({ id: row.id, nextStatus: "False Alarm" })
                }
              >
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
              </Button>
            </div>
          );
        },
      }),
    ],
    [track, threshold, verdictMutation]
  );

  const table = useReactTable({
    data: data?.items ?? [],
    columns,
    getCoreRowModel: getCoreRowModel(),
    manualPagination: true,
    pageCount: data?.total_pages ?? 1,
  });

  return (
    <div className="space-y-4">
      <Card className="p-4">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-5">
          <div className="relative lg:col-span-2">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(1);
              }}
              placeholder="Search narrative keywords or MSHA Document #..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 py-2 pl-9 pr-3 text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
            />
          </div>

          <select
            value={status}
            onChange={(e) => {
              setStatus(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
          >
            <option value="ALL">All Verdicts</option>
            <option value="Pending">Pending Review</option>
            <option value="Confirmed SIF">Confirmed SIF</option>
            <option value="False Alarm">False Alarm</option>
          </select>

          <select
            value={hazard}
            onChange={(e) => {
              setHazard(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
          >
            {HAZARD_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>
                {opt === "ALL" ? "All Hazard Categories" : opt}
              </option>
            ))}
          </select>

          <select
            value={codeFilter}
            onChange={(e) => {
              setCodeFilter(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
          >
            <option value="ALL">All Injury Codes</option>
            <option value="00_ONLY">Code 00 Only (No-Injury Near Miss)</option>
            <option value="SIF_ONLY">Actual SIF (Code 01 & 02)</option>
          </select>
        </div>

        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
          <label className="inline-flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={onlyFlagged}
              onChange={(e) => {
                setOnlyFlagged(e.target.checked);
                setPage(1);
              }}
              className="rounded border-slate-600 bg-slate-900 accent-sky-500"
            />
            <span>
              Only show incidents above live cutoff (
              <strong className="text-sky-400">{(threshold * 100).toFixed(1)}%</strong>)
            </span>
          </label>
          <span>
            {isFetching ? "Refreshing..." : `${data?.total ?? 0} matching incidents in queue`}
          </span>
        </div>
      </Card>

      <Card className="overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 bg-slate-900 text-xs uppercase tracking-wider text-slate-400">
              {table.getHeaderGroups().map((headerGroup) => (
                <tr key={headerGroup.id}>
                  {headerGroup.headers.map((header) => (
                    <th key={header.id} className="px-4 py-3 font-medium">
                      {header.isPlaceholder
                        ? null
                        : flexRender(header.column.columnDef.header, header.getContext())}
                    </th>
                  ))}
                </tr>
              ))}
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {isLoading ? (
                <tr>
                  <td colSpan={7} className="px-4 py-10 text-center text-xs text-slate-400">
                    Loading incident queue...
                  </td>
                </tr>
              ) : (data?.items.length ?? 0) === 0 ? (
                <tr>
                  <td colSpan={7} className="px-4 py-10 text-center text-xs text-slate-400">
                    No incidents match these filters. Try lowering the cutoff threshold.
                  </td>
                </tr>
              ) : (
                table.getRowModel().rows.map((row) => (
                  <tr
                    key={row.id}
                    onClick={() => setSelected(row.original)}
                    className="cursor-pointer transition hover:bg-slate-800/50"
                  >
                    {row.getVisibleCells().map((cell) => (
                      <td key={cell.id} className="px-4 py-3 align-top">
                        {flexRender(cell.column.columnDef.cell, cell.getContext())}
                      </td>
                    ))}
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        <div className="flex items-center justify-between border-t border-slate-800 px-4 py-3 text-xs text-slate-400">
          <span>
            Page {data?.page ?? 1} of {data?.total_pages ?? 1}
          </span>
          <div className="flex items-center gap-2">
            <Button
              variant="outline"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
            >
              <ChevronLeft className="h-3.5 w-3.5" /> Prev
            </Button>
            <Button
              variant="outline"
              disabled={page >= (data?.total_pages ?? 1)}
              onClick={() => setPage((p) => p + 1)}
            >
              Next <ChevronRight className="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>
      </Card>

      <Drawer
        open={selected !== null}
        onClose={() => setSelected(null)}
        title={selected ? `Incident #${selected.document_no}` : ""}
        subtitle={selected ? `${selected.degree_injury} (Code ${selected.degree_injury_cd})` : ""}
      >
        {selected && (
          <div className="space-y-5">
            <div className="grid grid-cols-3 gap-2.5">
              <Card className="p-3 ring-1 ring-pink-500/30 bg-pink-950/20">
                <div className="text-[10px] uppercase font-semibold text-pink-300">DistilBERT Score</div>
                <div className="mt-1 text-xl font-bold text-pink-400">
                  {((selected.bert_prob ?? 0) * 100).toFixed(1)}%
                </div>
              </Card>
              <Card className="p-3">
                <div className="text-[10px] uppercase text-slate-400">TF-IDF Precursor</div>
                <div className="mt-1 text-xl font-bold text-amber-400">
                  {(selected.precursor_prob * 100).toFixed(1)}%
                </div>
              </Card>
              <Card className="p-3">
                <div className="text-[10px] uppercase text-slate-400">TF-IDF Raw</div>
                <div className="mt-1 text-xl font-bold text-sky-400">
                  {(selected.raw_prob * 100).toFixed(1)}%
                </div>
              </Card>
            </div>

            <div>
              <div className="mb-1.5 text-xs font-medium text-slate-400">Detected Physical Hazards</div>
              <div className="flex flex-wrap gap-1.5">
                {selected.hazards.length > 0 ? (
                  selected.hazards.map((h) => (
                    <Badge key={h} variant="info">
                      {h}
                    </Badge>
                  ))
                ) : (
                  <Badge>General Operational Context</Badge>
                )}
              </div>
            </div>

            <div>
              <div className="mb-1.5 text-xs font-medium text-slate-400">Full MSHA Narrative</div>
              <div className="rounded-lg border border-slate-800 bg-slate-900 p-4 text-xs leading-relaxed text-slate-200">
                {selected.narrative}
              </div>
            </div>

            <div>
              <div className="mb-2 text-xs font-medium text-slate-400">
                Reviewer Verdict (Saved to SQLite / SQLModel)
              </div>
              <div className="flex flex-wrap gap-2">
                <Button
                  variant={selected.status === "Confirmed SIF" ? "danger" : "outline"}
                  onClick={() =>
                    verdictMutation.mutate({ id: selected.id, nextStatus: "Confirmed SIF" })
                  }
                >
                  <ShieldAlert className="h-3.5 w-3.5" /> Confirmed SIF
                </Button>
                <Button
                  variant={selected.status === "False Alarm" ? "success" : "outline"}
                  onClick={() =>
                    verdictMutation.mutate({ id: selected.id, nextStatus: "False Alarm" })
                  }
                >
                  <CheckCircle2 className="h-3.5 w-3.5" /> False Alarm
                </Button>
                <Button
                  variant={selected.status === "Pending" ? "primary" : "outline"}
                  onClick={() =>
                    verdictMutation.mutate({ id: selected.id, nextStatus: "Pending" })
                  }
                >
                  <XCircle className="h-3.5 w-3.5" /> Reset Pending
                </Button>
              </div>
            </div>
          </div>
        )}
      </Drawer>
    </div>
  );
}
