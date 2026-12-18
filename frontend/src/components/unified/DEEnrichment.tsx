import { useCallback, useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronRight, Download, Loader2, Network } from "lucide-react";
import type { DEResponse } from "@/api/de";
import {
  enrichGeneLists,
  runGsea,
  type EnrichmentResult,
  type GeneListEnrichmentResponse,
  type GseaRanking,
  type GseaResponse,
  type GseaTerm,
} from "@/api/enrichment";
import { collectionLabel } from "@/api/genesets";
import { HoverTip } from "@/components/common/InfoTip";
import { Help } from "@/components/common/Help";
import { MSigDBCollectionTree, DEFAULT_MSIGDB_COLLECTIONS } from "@/components/panels/MSigDBCollectionTree";
import { EnrichmentTermsTable } from "@/components/unified/EnrichmentTermsTable";
import { GseaResults } from "@/components/unified/GseaResults";
import { PathwayDiagramPanel, type OpenPathway } from "@/components/unified/PathwayDiagramPanel";
import { useEnrichmentSort } from "@/hooks/useEnrichmentSort";
import { useGeneSetScoring, type OnScoreGeneSet } from "@/hooks/useGeneSetScoring";
import { ScoringMethodChoice } from "@/components/common/ScoringMethodChoice";
import { downloadCsv } from "@/lib/csv";
import { deEnrichmentQuery } from "@/lib/de";
import { gseaSourceFromDE } from "@/lib/gsea";
import { hasPValues } from "@/lib/deMethods";
import { useViewStore } from "@/stores/viewStore";
import { errorMessage } from "@/lib/errorMessage";

type Side = "up" | "down";

/** What a positive and a negative NES mean when a trend's genes are ranked by their bend. */
const BEND_LABELS = { up: "Peak at the middle levels", down: "Dip at the middle levels" } as const;

/** The cut-offs a run used, to tell when the table has moved on since. */
interface RanWith {
  pThreshold: number;
  fcThreshold: number;
}

interface Props {
  datasetId: string;
  result: DEResponse;
  /** Display names of the two sides: up = higher in `labelA`. */
  labelA: string;
  labelB: string;
  /** The DE table's significance cut-offs; the gene lists use exactly these. */
  pThreshold: number;
  fcThreshold: number;
  onScoreGeneSet: OnScoreGeneSet;
  onGeneClick: (gene: string) => void;
}

/**
 * Over-representation of a DE result's significant genes: the up genes and,
 * separately, the down genes against the chosen collections, with every tested
 * gene as the background. Lives under the DE table so the cut-offs it uses are
 * the ones on screen. Beside it, preranked GSEA of every tested gene against the
 * same collections, which needs no cut-off.
 */
export function DEEnrichment({
  datasetId,
  result,
  labelA,
  labelB,
  pThreshold,
  fcThreshold,
  onScoreGeneSet,
  onGeneClick,
}: Props) {
  const askCopilot = useViewStore((s) => s.askCopilot);
  const [collections, setCollections] = useState<Set<string>>(
    new Set(DEFAULT_MSIGDB_COLLECTIONS),
  );
  const [excludeRiboMito, setExcludeRiboMito] = useState(true);
  const [showSets, setShowSets] = useState(false);
  const [data, setData] = useState<GeneListEnrichmentResponse | null>(null);
  const [ranWith, setRanWith] = useState<RanWith | null>(null);
  const [side, setSide] = useState<Side>("up");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [gsea, setGsea] = useState<GseaResponse | null>(null);
  const [gseaLoading, setGseaLoading] = useState(false);
  const [gseaError, setGseaError] = useState<string | null>(null);
  // A trend that tested a bend can be ranked by the bend instead of the rise or fall.
  const canRankByBend = result.bend != null && !!result.result_id;
  const [gseaRanking, setGseaRanking] = useState<GseaRanking>("linear");
  // A Reactome row's diagram, coloured by this DE result.
  const [openPathway, setOpenPathway] = useState<OpenPathway | null>(null);
  const openDiagram = useCallback(
    (r: { term: string; source_id?: string }) => {
      if (!r.source_id) return;
      setOpenPathway({
        stId: r.source_id,
        term: r.term,
        source: result.result_id ? { kind: "de", id: result.result_id } : null,
      });
    },
    [result],
  );

  const query = useMemo(
    () => deEnrichmentQuery(result, pThreshold, fcThreshold),
    [result, pThreshold, fcThreshold],
  );

  // A new DE result makes the enrichment of the old one meaningless.
  useEffect(() => {
    setData(null);
    setRanWith(null);
    setError(null);
    setGsea(null);
    setGseaError(null);
    setGseaRanking("linear");
    setOpenPathway(null);
  }, [result]);

  const run = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await enrichGeneLists(datasetId, {
        ...query,
        collections: Array.from(collections),
        exclude_ribo_mito: excludeRiboMito,
      });
      setData(res);
      setRanWith({ pThreshold, fcThreshold });
      setSide(res.up.n_genes_used > 0 || res.down.n_genes_used === 0 ? "up" : "down");
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setLoading(false);
    }
  }, [datasetId, query, collections, excludeRiboMito, pThreshold, fcThreshold]);

  // Every tested gene, ranked by the test's statistic (signed -log10 p for pseudobulk), or by
  // a trend's bend statistic when asked.
  const byBendAsked = canRankByBend && gseaRanking === "bend";
  const runGseaForResult = useCallback(async () => {
    setGseaLoading(true);
    setGseaError(null);
    try {
      const res = await runGsea(datasetId, {
        ...gseaSourceFromDE(result),
        collections: Array.from(collections),
        exclude_ribo_mito: excludeRiboMito,
        ...(byBendAsked ? { ranking: "bend" as const } : {}),
      });
      setGsea(res);
    } catch (e) {
      setGseaError(errorMessage(e));
    } finally {
      setGseaLoading(false);
    }
  }, [datasetId, result, collections, excludeRiboMito, byBendAsked]);

  const { scoreGenes, scoringName } = useGeneSetScoring(datasetId, onScoreGeneSet, onGeneClick);
  const shown = data ? data[side].results : [];
  const { sorted, sortField, sortDir, onSort } = useEnrichmentSort(shown);

  const higherIn = useCallback((s: Side) => (s === "up" ? labelA : labelB), [labelA, labelB]);

  const askAboutTerm = useCallback(
    (r: EnrichmentResult) => {
      askCopilot(
        `In a differential-expression comparison of ${labelA} vs ${labelB}, the genes higher in ` +
          `${higherIn(side)} are enriched for "${r.term}" (${collectionLabel(r)}, adjusted p ` +
          `${r.adjusted_pvalue.toExponential(2)}, ${r.overlap_count} of its ${r.gene_count} genes). ` +
          `Genes driving it: ${r.genes.slice(0, 12).join(", ")}. What does this suggest biologically?`,
      );
    },
    [askCopilot, labelA, labelB, side, higherIn],
  );

  // The shown run's own ranking, not the choice made since.
  const byBend = gsea?.ranking === "bend";
  const gseaLabels = useMemo(
    () =>
      byBend
        ? { up: BEND_LABELS.up, down: BEND_LABELS.down }
        : { up: `Higher in ${labelA}`, down: `Higher in ${labelB}` },
    [labelA, labelB, byBend],
  );

  const askAboutGseaTerm = useCallback(
    (r: GseaTerm) => {
      if (byBend) {
        askCopilot(
          `In a GSEA of a differential-expression trend over ordered levels from ${labelB} to ${labelA} ` +
            `(all tested genes ranked by ${gsea?.rank_metric_label ?? "the bend statistic"}), the genes of ` +
            `"${r.term}" (${collectionLabel(r)}) ${r.nes > 0 ? "peak" : "dip"} at the middle levels: NES ` +
            `${r.nes.toFixed(2)}, FDR ${r.fdr.toExponential(2)}. Leading-edge genes: ` +
            `${r.leading_edge.slice(0, 15).join(", ")}. What does this suggest biologically?`,
        );
        return;
      }
      const higher = r.nes > 0 ? labelA : labelB;
      askCopilot(
        `In a GSEA of a differential-expression comparison of ${labelA} vs ${labelB} (all tested genes ` +
          `ranked by ${gsea?.rank_metric_label ?? "the test statistic"}), "${r.term}" ` +
          `(${collectionLabel(r)}) is enriched among the genes higher in ${higher}: NES ` +
          `${r.nes.toFixed(2)}, FDR ${r.fdr.toExponential(2)}. Leading-edge genes: ` +
          `${r.leading_edge.slice(0, 15).join(", ")}. What does this suggest biologically?`,
      );
    },
    [askCopilot, labelA, labelB, gsea, byBend],
  );

  const exportCsv = useCallback(() => {
    if (!data) return;
    const rows = (["up", "down"] as const).flatMap((s) =>
      data[s].results.map((r) => [
        `higher in ${higherIn(s)}`,
        r.term,
        collectionLabel(r),
        r.pvalue.toExponential(4),
        r.adjusted_pvalue.toExponential(4),
        `${r.overlap_count}/${r.gene_count}`,
        r.genes.join(";"),
      ]),
    );
    downloadCsv(
      `de_enrichment_${result.label}_${datasetId}.csv`,
      ["direction", "term", "collection", "p_value", "adj_pvalue", "overlap", "genes"],
      rows,
    );
  }, [data, result.label, datasetId, higherIn]);

  const stale =
    ranWith !== null &&
    (ranWith.pThreshold !== pThreshold || ranWith.fcThreshold !== fcThreshold);
  const nothingToTest = query.up.length === 0 && query.down.length === 0;
  // Logistic regression gives no p-values, so no gene is significant to test.
  const noPValues = !hasPValues(result);
  const fmt = (n: number) => n.toLocaleString();

  return (
    <div className="flex flex-col gap-2 rounded-lg border border-slate-200 p-2.5 text-xs">
      <div className="flex items-center gap-2">
        <Network className="h-3.5 w-3.5 flex-shrink-0 text-slate-400" />
        <span className="font-semibold text-slate-700">
          <HoverTip
            tip={
              <>
                Over-representation (hypergeometric test, Benjamini-Hochberg adjusted) of the significant
                genes in the table above: the genes higher in {labelA} and, separately, those higher in{" "}
                {labelB}, so two opposing programmes are not blurred into one. The background is every
                gene this DE tested, not every gene the collections name. GSEA instead ranks every tested
                gene (by the test&apos;s statistic: Wilcoxon z, Welch t or the logistic regression
                coefficient; sign(log2FC) × −log10(p) for pseudobulk) and asks
                whether a set&apos;s genes bunch at the top or bottom, so it needs no cut-off and finds
                programmes of many small shifts; the leading edge is the genes that drive it.
              </>
            }
          >
            Pathway enrichment
          </HoverTip>
        </span>
        <span className="flex-1 truncate text-slate-500">
          {fmt(query.up.length)} up · {fmt(query.down.length)} down
        </span>
        <button
          onClick={run}
          disabled={loading || nothingToTest || collections.size === 0}
          title={
            noPValues
              ? "Logistic regression gives no p-values, so no genes are significant to enrich: GSEA ranks every gene by its coefficient"
              : nothingToTest
                ? "No genes pass the thresholds"
                : "Enrich the up and down genes"
          }
          className="flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 font-medium text-white transition hover:bg-primary/90 disabled:opacity-50"
        >
          {loading && <Loader2 className="h-3 w-3 animate-spin" />}
          Enrich
        </button>
        <button
          onClick={runGseaForResult}
          disabled={gseaLoading || result.genes.length === 0 || collections.size === 0}
          title={
            byBendAsked
              ? "GSEA on every tested gene, ranked by its bend: no cut-off"
              : "GSEA on every tested gene, ranked: no cut-off"
          }
          className="flex items-center gap-1.5 rounded-md border border-primary px-3 py-1.5 font-medium text-primary transition hover:bg-primary/5 disabled:opacity-50"
        >
          {gseaLoading && <Loader2 className="h-3 w-3 animate-spin" />}
          GSEA
        </button>
      </div>

      {canRankByBend && (
        <div className="flex items-center justify-end gap-1.5 text-[11px] text-slate-500">
          <span>GSEA:</span>
          <Help id="enrichment.gsea-rank-by" align="right">Rank by</Help>
          <div role="group" aria-label="GSEA ranking" className="flex rounded-md border border-slate-200 p-0.5">
            {(["linear", "bend"] as const).map((k) => (
              <button
                key={k}
                onClick={() => setGseaRanking(k)}
                aria-pressed={gseaRanking === k}
                className={`rounded px-2 py-0.5 transition ${
                  gseaRanking === k ? "bg-primary font-medium text-white" : "text-slate-500 hover:text-slate-700"
                }`}
              >
                {k === "linear" ? "trend" : "bend"}
              </button>
            ))}
          </div>
        </div>
      )}

      <button
        onClick={() => setShowSets((v) => !v)}
        aria-expanded={showSets}
        className="flex items-center gap-1 self-start text-[11px] text-slate-500 hover:text-slate-700"
      >
        {showSets ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
        Gene sets: {collections.size} collection{collections.size === 1 ? "" : "s"}
        {excludeRiboMito ? ", ribosomal / mito genes left out" : ""}
      </button>
      {showSets && (
        <div className="flex flex-col gap-2">
          <label className="flex items-center gap-1.5 text-[11px] text-slate-600">
            <input
              type="checkbox"
              checked={excludeRiboMito}
              onChange={(e) => setExcludeRiboMito(e.target.checked)}
              className="h-3 w-3 rounded border-slate-300"
            />
            Exclude ribosomal / mitochondrial genes (from the gene lists, not the background)
          </label>
          <MSigDBCollectionTree
            selected={collections}
            onChange={setCollections}
            datasetId={datasetId}
            compact
          />
        </div>
      )}

      {error && (
        <div className="rounded border border-red-200 bg-red-50 p-2 text-red-700">{error}</div>
      )}
      {gseaError && (
        <div className="rounded border border-red-200 bg-red-50 p-2 text-red-700">GSEA: {gseaError}</div>
      )}
      {gseaLoading && !gsea && (
        <p className="text-[10px] text-slate-400">
          Running GSEA: a few seconds for Hallmark, up to ~30 s for many collections.
        </p>
      )}

      {data && ranWith && (
        <div className={`flex flex-col gap-2 ${stale ? "opacity-60" : ""}`}>
          <p className="text-[10px] leading-snug text-slate-500">
            Genes with adj. p &le; {ranWith.pThreshold} and |log2FC| &ge;{" "}
            {ranWith.fcThreshold.toFixed(2)}: {fmt(data.up.n_genes_used)} higher in {labelA},{" "}
            {fmt(data.down.n_genes_used)} higher in {labelB}
            {data.up.n_excluded_ribo_mito + data.down.n_excluded_ribo_mito > 0 &&
              ` (${fmt(data.up.n_excluded_ribo_mito + data.down.n_excluded_ribo_mito)} ribosomal / mito left out)`}
            . Background: the {fmt(data.background_n)} genes tested. {data.collections.length}{" "}
            collection{data.collections.length === 1 ? "" : "s"}.
          </p>
          {data.warning && (
            <p role="note" className="rounded border border-amber-200 bg-amber-50 px-1.5 py-1 text-amber-800">
              {data.warning}
            </p>
          )}
          {stale && (
            <p role="status" className="rounded border border-amber-200 bg-amber-50 px-1.5 py-1 text-amber-800">
              The table&apos;s cut-off is now |log2FC| &ge; {fcThreshold.toFixed(2)}; this enrichment
              used {ranWith.fcThreshold.toFixed(2)}. Enrich again to match.
            </p>
          )}

          <div className="flex items-center gap-2">
            <div className="flex min-w-0 flex-1 rounded-md border border-slate-200 p-0.5">
              {(["up", "down"] as const).map((s) => {
                const n = data[s].n_significant;
                return (
                  <button
                    key={s}
                    onClick={() => setSide(s)}
                    title="Terms with adjusted p < 0.05"
                    className={`flex-1 truncate rounded px-2 py-1 transition ${
                      side === s ? "bg-primary font-medium text-white" : "text-slate-500 hover:text-slate-700"
                    }`}
                  >
                    Higher in {higherIn(s)} · {n} term{n === 1 ? "" : "s"}
                  </button>
                );
              })}
            </div>
            <button
              onClick={exportCsv}
              title="Export both directions as CSV"
              className="flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2 py-1 text-slate-600 hover:bg-slate-50"
            >
              <Download className="h-3 w-3" />
              CSV
            </button>
          </div>

          {data[side].n_genes_used === 0 ? (
            <p className="py-2 text-center text-slate-400">
              No significant genes higher in {higherIn(side)} to test.
            </p>
          ) : sorted.length === 0 ? (
            <p className="py-2 text-center text-slate-400">
              No gene set shares a gene with these {fmt(data[side].n_genes_used)} genes.
            </p>
          ) : (
            <>
              {data[side].n_terms > data[side].results.length && (
                <p className="text-[10px] text-slate-400">
                  The {fmt(data[side].results.length)} most significant of{" "}
                  {fmt(data[side].n_terms)} gene sets sharing a gene with these genes.
                </p>
              )}
              <ScoringMethodChoice label="Click a term to score it with" />
              <EnrichmentTermsTable
                results={sorted}
                sortField={sortField}
                sortDir={sortDir}
                onSort={onSort}
                onTermClick={(r) => scoreGenes(r.genes, r.term)}
                onAsk={askAboutTerm}
                scoringTerm={scoringName}
                onDiagram={openDiagram}
                className="max-h-72"
              />
            </>
          )}
        </div>
      )}

      {gsea && (
        <div className="flex flex-col gap-1.5 border-t border-slate-100 pt-2">
          <div className="flex flex-wrap items-center gap-2">
            <h4 className="text-[11px] font-semibold text-slate-700">
              {byBend ? (
                <Help id="enrichment.gsea-bend">GSEA: every tested gene, ranked by bend</Help>
              ) : (
                <Help id="enrichment.gsea">GSEA: every tested gene, ranked</Help>
              )}
            </h4>
            <ScoringMethodChoice label="Score terms with" className="ml-auto" />
          </div>
          <GseaResults
            data={gsea}
            labels={gseaLabels}
            csvName={`de_gsea_${result.label}_${datasetId}`}
            onTermClick={(r) => scoreGenes(r.leading_edge, r.term)}
            onAsk={askAboutGseaTerm}
            scoringTerm={scoringName}
            onDiagram={openDiagram}
          />
        </div>
      )}

      {openPathway && (
        <PathwayDiagramPanel datasetId={datasetId} open={openPathway} onClose={() => setOpenPathway(null)} />
      )}
    </div>
  );
}
