import { useCallback, useEffect, useMemo, useState } from "react";
import { AlertTriangle, Download, FlaskConical, Loader2 } from "lucide-react";
import { computeDETrend, type DEBendGene, type DEResponse } from "@/api/de";
import { getPerDonorExpression } from "@/api/donors";
import { Help } from "@/components/common/Help";
import { LevelOrder } from "@/components/common/LevelOrder";
import { RequestError } from "@/components/common/RequestError";
import { DonorBoxPlot } from "@/components/plots/DonorBoxPlot";
import { DEEnrichment } from "@/components/unified/DEEnrichment";
import type { OnScoreGeneSet } from "@/hooks/useGeneSetScoring";
import { downloadCsv } from "@/lib/csv";
import type { DonorPoint } from "@/lib/donorPlot";
import { errorMessage } from "@/lib/errorMessage";
import { formatPValue, prettyObsLabel } from "@/lib/formatting";
import { MIN_TREND_LEVELS, orderText } from "@/lib/orderedLevels";
import { useOnScreenStore } from "@/stores/onScreenStore";

const MAX_LEVELS = 12;
const P_MAX = 0.05;
const ROWS = 200;
const LEVEL_COLOR = "rgb(37, 99, 235)";

interface Props {
  datasetId: string;
  datasetName?: string;
  /** The column whose values are the levels, and those values in its own (saved) order. */
  column: string;
  values: readonly string[];
  withinCol: string;
  withinVal: string;
  replicateKey: string;
  covariates: string[];
  selectCls: string;
  onGeneClick: (gene: string) => void;
  onScoreGeneSet: OnScoreGeneSet;
}

type TrendRow = DEResponse["genes"][number] & { bend: DEBendGene | null };

/** Genes that rise (logFC > 0) or fall along the order at adjusted p < 0.05, and with a bend
 *  tested those that peak (bend > 0) or dip at bend FDR < 0.05; each gene once, by its smaller
 *  adjusted p. */
export function trendRows(result: DEResponse): {
  rising: number;
  falling: number;
  peak: number;
  dip: number;
  rows: TrendRow[];
} {
  const bendOf = new Map((result.bend ?? []).map((b) => [b.gene, b]));
  const linear = (g: DEResponse["genes"][number]) =>
    g.pval_adj != null && g.pval_adj < P_MAX;
  const bends = (result.bend ?? []).filter((b) => b.pval_adj < P_MAX);
  const best = (g: TrendRow) =>
    Math.min(g.pval_adj ?? 1, g.bend?.pval_adj ?? 1);
  const rows = result.genes
    .map((g) => ({ ...g, bend: bendOf.get(g.gene) ?? null }))
    .filter((g) => linear(g) || (g.bend != null && g.bend.pval_adj < P_MAX))
    .sort(
      (a, b) =>
        best(a) - best(b) ||
        Math.abs(b.logfoldchange) - Math.abs(a.logfoldchange),
    );
  const sig = result.genes.filter(linear);
  return {
    rising: sig.filter((g) => g.logfoldchange > 0).length,
    falling: sig.filter((g) => g.logfoldchange < 0).length,
    peak: bends.filter((b) => b.bend > 0).length,
    dip: bends.filter((b) => b.bend < 0).length,
    rows,
  };
}

/**
 * DE between groups, ordered: a linear trend over three or more levels of one column on
 * donor pseudobulk (POST /de/trend), its genes, and one gene's donors per level.
 */
export function DETrendPanel({
  datasetId,
  datasetName,
  column,
  values,
  withinCol,
  withinVal,
  replicateKey,
  covariates,
  selectCls,
  onGeneClick,
  onScoreGeneSet,
}: Props) {
  const [levels, setLevels] = useState<string[]>([]);
  const [pbMethod, setPbMethod] = useState<"voom" | "edger_ql">("voom");
  const [withBend, setWithBend] = useState(false);
  const [result, setResult] = useState<DEResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [points, setPoints] = useState<{
    gene: string;
    points: DonorPoint[];
    label: string;
  } | null>(null);
  const [plotError, setPlotError] = useState<string | null>(null);

  // A new column starts from its own order (the saved category order).
  const valuesKey = values.join("\u001f");
  useEffect(() => {
    setLevels(values.slice(0, MAX_LEVELS));
    setResult(null);
    setPicked(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- valuesKey stands for values
  }, [column, valuesKey]);

  const setOnScreenDE = useOnScreenStore((s) => s.setDE);
  useEffect(() => {
    if (result?.result_id)
      setOnScreenDE({ id: result.result_id, label: result.label });
  }, [result, setOnScreenDE]);
  useEffect(() => () => setOnScreenDE(null), [setOnScreenDE]);

  const run = useCallback(async () => {
    setLoading(true);
    setError(null);
    setPicked(null);
    try {
      const scoped = withinCol && withinVal;
      const res = await computeDETrend(datasetId, {
        split_by: column,
        levels,
        replicate_key: replicateKey,
        pb_method: pbMethod,
        ...(scoped
          ? { within_column: withinCol, within_value: withinVal }
          : {}),
        ...(covariates.length ? { covariates } : {}),
        ...(withBend ? { trend: "linear+quadratic" as const } : {}),
      });
      setResult(res);
    } catch (e) {
      setResult(null);
      setError(errorMessage(e));
    } finally {
      setLoading(false);
    }
  }, [
    datasetId,
    column,
    levels,
    replicateKey,
    pbMethod,
    withinCol,
    withinVal,
    covariates,
    withBend,
  ]);

  // One gene's donors per level: log2(CPM + 1) of each donor's summed counts, the scale
  // the pseudobulk test works on.
  useEffect(() => {
    if (!picked || !result?.trend) return;
    let cancelled = false;
    setPlotError(null);
    const lv = result.trend.levels;
    const scoped = withinCol && withinVal;
    getPerDonorExpression(datasetId, {
      gene: picked,
      groupby: scoped ? withinCol : column,
      ...(scoped ? { condition: column } : {}),
      sample: replicateKey,
      method: "cpm",
    })
      .then((r) => {
        if (cancelled) return;
        const pts = scoped
          ? r.points.filter(
              (p) => p.group === withinVal && lv.includes(p.condition),
            )
          : r.points
              .filter((p) => lv.includes(p.group))
              .map((p) => ({ ...p, condition: p.group, group: picked }));
        setPoints({ gene: picked, points: pts, label: r.value_label });
      })
      .catch((e) => !cancelled && setPlotError(errorMessage(e)));
    return () => {
      cancelled = true;
    };
  }, [picked, result, datasetId, column, withinCol, withinVal, replicateKey]);

  const table = useMemo(() => (result ? trendRows(result) : null), [result]);
  const trend = result?.trend ?? null;
  const bendTested = result?.bend != null;

  const exportCsv = useCallback(() => {
    if (!result) return;
    const bendOf = new Map((result.bend ?? []).map((b) => [b.gene, b]));
    const withBendCols = result.bend != null;
    downloadCsv(
      `de_trend_${column}_${datasetId}.csv`,
      [
        "gene",
        "log2fc_per_step",
        "pval",
        "pval_adj",
        ...(withBendCols ? ["bend_log2", "bend_pval", "bend_fdr"] : []),
      ],
      result.genes.map((g) => {
        const b = bendOf.get(g.gene);
        return [
          g.gene,
          g.logfoldchange,
          g.pval ?? "",
          g.pval_adj ?? "",
          ...(withBendCols ? [b?.bend ?? "", b?.pval ?? "", b?.pval_adj ?? ""] : []),
        ];
      }),
    );
  }, [result, column, datasetId]);

  const warnings = result
    ? [
        ...(result.technology_warnings ?? []),
        ...(result.replicate_warnings ?? []),
        ...(result.covariate_notes ?? []),
      ]
    : [];

  return (
    <div className="flex flex-col gap-2">
      <LevelOrder
        options={values}
        value={levels}
        onChange={(next) => {
          // A result belongs to the order it ran on: a new order waits for Compute trend.
          setLevels(next);
          setResult(null);
          setPicked(null);
        }}
      />
      <div className="flex items-center gap-1.5">
        <span className="w-12 font-medium text-slate-500">Model</span>
        <select
          aria-label="Trend model"
          value={pbMethod}
          onChange={(e) => setPbMethod(e.target.value as "voom" | "edger_ql")}
          className={selectCls}
        >
          <option value="voom">limma-voom (default)</option>
          <option value="edger_ql">edgeR QL</option>
        </select>
        <label className="ml-2 flex items-center gap-1.5 text-slate-500">
          <input
            type="checkbox"
            checked={withBend}
            onChange={(e) => {
              // A result belongs to the tests it ran: a changed choice waits for Compute trend.
              setWithBend(e.target.checked);
              setResult(null);
              setPicked(null);
            }}
            className="h-3 w-3"
          />
          <Help id="de.quadratic">Also test a bend</Help>
        </label>
      </div>
      <p className="text-[10px] leading-snug text-slate-500">
        Sums each donor&apos;s raw counts per level and tests, gene by gene, for
        a steady rise or fall across the levels in this order (one line through
        them, the levels&apos; own means allowed), with the donors as
        replicates. Needs at least 2 donors on every level with 10+ cells each.
      </p>
      <div className="flex items-center justify-between gap-2">
        <span className="text-slate-500">
          Up = rises toward{" "}
          <span className="font-semibold text-slate-700">
            {levels[levels.length - 1] ?? "…"}
          </span>
        </span>
        <button
          onClick={run}
          disabled={
            loading || levels.length < MIN_TREND_LEVELS || !replicateKey
          }
          className="flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 font-medium text-white transition hover:bg-primary/90 disabled:opacity-50"
        >
          {loading ? (
            <Loader2 className="h-3 w-3 animate-spin" />
          ) : (
            <FlaskConical className="h-3 w-3" />
          )}
          Compute trend
        </button>
      </div>
      <RequestError message={error} />

      {result && trend && table && (
        <div
          className="flex flex-col gap-2 rounded-lg border border-slate-200 bg-white p-2.5"
          data-testid="de-trend-result"
        >
          <div className="flex items-center gap-2">
            <h4 className="text-xs font-semibold text-slate-700">
              {table.rising} genes rise and {table.falling} fall along{" "}
              {orderText(trend.levels)} (adj. p &lt; {P_MAX})
            </h4>
            <button
              onClick={exportCsv}
              title="Export every tested gene as CSV"
              className="ml-auto flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2 py-0.5 text-[10px] text-slate-600 hover:bg-slate-50"
            >
              <Download className="h-3 w-3" /> CSV
            </button>
          </div>
          <p className="text-[10px] text-slate-500">
            {result.label}:{" "}
            {trend.levels
              .map((l) => `${l} ${trend.n_samples[l] ?? 0}`)
              .join(", ")}{" "}
            donor samples
            {trend.paired
              ? " (every donor on every level: blocked on donor)"
              : trend.blocked_on
                ? ` (blocked on ${prettyObsLabel(trend.blocked_on)}, a covariate)`
                : ""}
            ; {result.n_genes_tested ?? "?"} genes tested; design{" "}
            {result.design}.
          </p>
          {bendTested && (
            <p className="text-[11px] font-medium text-slate-700">
              Bend: {table.peak} genes peak and {table.dip} dip along the levels
              (bend FDR &lt; {P_MAX}); the table lists genes past either test.
            </p>
          )}
          {warnings.map((w) => (
            <div
              key={w}
              role="alert"
              className="flex gap-1.5 rounded border border-amber-200 bg-amber-50 px-2 py-1.5 text-[11px] text-amber-800"
            >
              <AlertTriangle className="mt-0.5 h-3 w-3 flex-shrink-0" />
              <span>{w}</span>
            </div>
          ))}
          <div className="max-h-72 overflow-y-auto">
            <table className="w-full text-[11px]">
              <thead className="sticky top-0 bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-2 py-1 text-left font-medium">Gene</th>
                  <th className="px-2 py-1 text-right font-medium">
                    <Help id="de.per-step" align="right">
                      log2FC per step
                    </Help>
                  </th>
                  <th className="px-2 py-1 text-right font-medium">adj. p</th>
                  {bendTested && (
                    <>
                      <th className="px-2 py-1 text-right font-medium">
                        <Help id="de.bend" align="right">
                          Bend (log2)
                        </Help>
                      </th>
                      <th
                        className="px-2 py-1 text-right font-medium"
                        title="FDR of the bend test (the quadratic term), apart from the trend's"
                      >
                        Bend FDR
                      </th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody>
                {table.rows.slice(0, ROWS).map((g) => (
                  <tr
                    key={g.gene}
                    onClick={() => setPicked(g.gene)}
                    aria-selected={picked === g.gene}
                    className={`cursor-pointer border-b border-slate-50 hover:bg-slate-50 ${picked === g.gene ? "bg-primary/10" : ""}`}
                  >
                    <td className="px-2 py-1 font-medium text-slate-800">
                      {g.gene}
                    </td>
                    <td
                      className={`px-2 py-1 text-right tabular-nums ${g.logfoldchange > 0 ? "text-rose-700" : "text-blue-700"}`}
                    >
                      {g.logfoldchange.toFixed(3)}
                    </td>
                    <td className="px-2 py-1 text-right tabular-nums text-slate-600">
                      {formatPValue(g.pval_adj ?? 1)}
                    </td>
                    {bendTested && (
                      <>
                        <td
                          className={`px-2 py-1 text-right tabular-nums ${g.bend == null ? "text-slate-400" : g.bend.bend > 0 ? "text-rose-700" : "text-blue-700"}`}
                        >
                          {g.bend == null ? "–" : g.bend.bend.toFixed(3)}
                        </td>
                        <td className="px-2 py-1 text-right tabular-nums text-slate-600">
                          {g.bend == null ? "–" : formatPValue(g.bend.pval_adj)}
                        </td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
            {table.rows.length > ROWS && (
              <p className="pt-1 text-[10px] text-slate-400">
                First {ROWS} of {table.rows.length}; the CSV has every tested
                gene.
              </p>
            )}
          </div>
          <p className="text-[10px] text-slate-400">
            Click a gene to plot its donors per level.
          </p>
          <RequestError message={plotError} />
          {points && picked === points.gene && (
            <div className="flex flex-col gap-1">
              <DonorBoxPlot
                points={points.points}
                groups={[withinVal && withinCol ? withinVal : points.gene]}
                conditions={trend.levels}
                sampleKey={prettyObsLabel(replicateKey)}
                colorOf={() => LEVEL_COLOR}
                valueLabel={points.label}
                format={(v) => v.toFixed(2)}
                title={`${points.gene}: each donor per level`}
                plotName={`de_trend_${points.gene}`}
                datasetName={datasetName}
                note={
                  bendTested
                    ? "Levels left to right in the tested order; one point per donor sample. The tests fit a line and a bend through the levels."
                    : "Levels left to right in the tested order; one point per donor sample. The test fits one line through the levels."
                }
              />
              <button
                onClick={() => onGeneClick(points.gene)}
                className="self-start text-[10px] text-primary hover:underline"
              >
                Show {points.gene} on the plot
              </button>
            </div>
          )}
          {result.result_id && (
            <DEEnrichment
              datasetId={datasetId}
              result={result}
              labelA={trend.levels[trend.levels.length - 1]!}
              labelB={trend.levels[0]!}
              pThreshold={P_MAX}
              fcThreshold={0}
              onScoreGeneSet={onScoreGeneSet}
              onGeneClick={onGeneClick}
            />
          )}
        </div>
      )}
    </div>
  );
}
