import type { DEGene, DEResponse } from "@/api/de";
import type { ObsColumnInfo } from "@/api/types";
import { formatPct } from "@/lib/deDetection";
import { formatPValue } from "@/lib/formatting";
import { sizeCautionForCopilot } from "@/lib/transcriptomeSize";
import { compositionCautionForCopilot } from "@/lib/deComposition";
import { hasPValues, methodLabel } from "@/lib/deMethods";

/** Most-specific first: a donor column beats a per-sample one, which may also
 *  encode the condition (sample = donor x condition still works, unpaired). */
const REPLICATE_PATTERNS: RegExp[] = [
  /donor/i,
  /patient/i,
  /individual/i,
  /^ind$/i,
  /subject/i,
  /participant/i,
  /replicate/i,
  /sample/i,
  /orig[._]ident/i,
];
/** The first of them name a person (backend core/replicates.py PERSON_PATTERNS). */
const N_PERSON_PATTERNS = 6;

/** The backend caps pseudobulk samples at this (core/pseudobulk.py MAX_SAMPLES);
 *  a column with more levels is per-cell, not per-donor. */
const MAX_REPLICATE_LEVELS = 300;

/** Columns that could hold donors/samples: 2..300 distinct values, excluding the
 *  columns already used to split or scope the comparison. */
export function replicateColumns(
  cols: ObsColumnInfo[] | undefined,
  exclude: string[],
): ObsColumnInfo[] {
  return (cols ?? []).filter(
    (c) =>
      !exclude.includes(c.name) &&
      c.n_unique >= 2 &&
      c.n_unique <= MAX_REPLICATE_LEVELS &&
      !/float|bool/i.test(c.dtype),
  );
}

/** Words that make a donor- or sample-named column an attribute of the person or sample
 *  (CELLxGENE's donor_age, donor_cause_of_death, sample_preservation_method), never the
 *  person. The same list and rule as backend core/replicates.py ATTRIBUTE_WORDS (a test
 *  compares them). */
export const ATTRIBUTE_WORDS: ReadonlySet<string> = new Set([
  "age", "ages", "sex", "gender", "bmi", "cause", "death", "living", "alive", "ethnicity", "ethnic",
  "race", "ancestry", "weight", "height", "smoker", "smoking", "alcohol", "status", "disease",
  "diagnosis", "condition", "type", "group", "cohort", "tissue", "organ", "site", "region",
  "location", "time", "day", "days", "year", "years", "date", "stage", "grade", "treatment",
  "therapy", "history", "collection", "method", "process", "derivation", "preservation", "source",
  "origin", "development", "genotype", "phenotype", "outcome", "survival", "response", "protocol",
  "assay", "chemistry", "interval", "handling", "batch",
  "resample", "resampled", "resampling",
  "category", "categories", "class", "classification", "sampletype", "diseases", "cmv", "serostatus",
  "times", "pregnant", "reported", "provided", "retrieval", "leiden", "louvain", "cluster", "clusters",
]);
/** Words that say WHICH person or sample (donor_id, sample_uuid, orig.ident). */
const WHO_WORDS: ReadonlySet<string> = new Set([
  "donor", "donors", "patient", "patients", "individual", "ind", "subject", "participant",
  "replicate", "rep", "sample", "samples", "orig", "ident",
  "id", "ids", "name", "label", "code", "key", "nr", "nb", "no", "num", "number", "uuid", "guid", "barcode",
  "tag", "hash", "accession", "short", "index", "idx", "alias",
]);
const NOT_AN_ENDING = new Set(["donor", "patient", "sample", "subject"]);

function nameWords(name: string): string[] {
  return (name.match(/[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+/g) ?? []).map((w) => w.toLowerCase());
}

/** A donor- or sample-named column holding an attribute (donor_age), not the person.
 *  A name ending in an identifier word (donor_id, patient_group_id) is the person, unless the
 *  identifier is an ontology term's (donor_diseases_term_name). */
export function isAttributeColumn(name: string): boolean {
  const words = nameWords(name);
  const last = words[words.length - 1];
  if (words.slice(0, -1).includes("term") && words.some((w) => ATTRIBUTE_WORDS.has(w))) return true;
  if (last === undefined || (WHO_WORDS.has(last) && !NOT_AN_ENDING.has(last))) return false;
  // "re" then "sample" as two words (re_sample, ReSample): a second draw, not which sample.
  const resampled = words.some((w, i) => w === "re" && (words[i + 1] ?? "").startsWith("sampl"));
  return resampled || words.some((w) => ATTRIBUTE_WORDS.has(w));
}

/** Every word says who (donor_id, Donor): ranked before other matches of its pattern. */
function namesWho(name: string): boolean {
  return nameWords(name).every((w) => WHO_WORDS.has(w) || /^\d+$/.test(w));
}

/** Fewer values than this and a column named for a sample, a replicate or orig.ident is more
 *  often a flag or a condition than the samples (backend core/replicates.py
 *  MIN_REPLICATE_VALUES). Never applied to a column named for the person: two donors are
 *  two donors. */
export const MIN_REPLICATE_VALUES = 3;
/** More distinct values than this share of the cells: a per-cell column (a barcode), never
 *  the samples (backend core/replicates.py PER_CELL_SHARE). */
export const PER_CELL_SHARE = 0.5;

/** Pre-select the most donor-like column, or "" when none looks like one: the backend's
 *  ranking (core/replicates.py donor_candidates; the shared fixture's `picks` hold the two
 *  together). By name, per pattern an id-like name (donor_id) first. A column named for the
 *  person keeps that place whatever its number of values (two donors are the unit); the
 *  sample-named ones with under MIN_REPLICATE_VALUES values go last. Attributes (donor_age,
 *  Resample) never, nor a column with about a value per cell (`nCells`: the dataset's). */
export function suggestReplicateColumn(cols: ObsColumnInfo[], nCells?: number | null): string {
  const usable = cols.filter(
    (c) => c.n_unique > 1 && !isAttributeColumn(c.name) && !(nCells && c.n_unique > PER_CELL_SHARE * nCells),
  );
  const ranked: ObsColumnInfo[] = [];
  const few: ObsColumnInfo[] = [];
  REPLICATE_PATTERNS.forEach((re, i) => {
    const hits = usable.filter((c) => re.test(c.name) && !ranked.includes(c) && !few.includes(c));
    for (const c of [...hits.filter((h) => namesWho(h.name)), ...hits.filter((h) => !namesWho(h.name))]) {
      (i < N_PERSON_PATTERNS || c.n_unique >= MIN_REPLICATE_VALUES ? ranked : few).push(c);
    }
  });
  return (ranked[0] ?? few[0])?.name ?? "";
}

/** What the DE table calls significant; the enrichment hand-off uses the same rule. */
export function isSignificant(g: DEGene, pThreshold: number, fcThreshold: number): boolean {
  // No p-value (logistic regression): nothing is significant, nothing pretends to be.
  return g.pval_adj != null && g.pval_adj <= pThreshold && Math.abs(g.logfoldchange) >= fcThreshold;
}

/** The gene lists an enrichment of a DE result tests. */
export interface DEEnrichmentQuery {
  /** Significant and higher in A (log2FC > 0). */
  up: string[];
  /** Significant and higher in B (log2FC < 0). */
  down: string[];
  /** Every gene the DE tested: the universe the two lists were drawn from. */
  background: string[];
}

/** Split a DE result into its significant up / down genes, with the tested genes as background. */
export function deEnrichmentQuery(
  r: DEResponse,
  pThreshold: number,
  fcThreshold: number,
): DEEnrichmentQuery {
  const up: string[] = [];
  const down: string[] = [];
  for (const g of r.genes) {
    if (!isSignificant(g, pThreshold, fcThreshold)) continue;
    if (g.logfoldchange > 0) up.push(g.gene);
    else if (g.logfoldchange < 0) down.push(g.gene);
  }
  return { up, down, background: r.genes.map((g) => g.gene) };
}

// ---------------------------------------------------------------------------
// "Ask the co-pilot" about a DE result. DE results live only in the subtab (they
// are not stored in the dataset), so, like the other subtabs, the question
// itself carries the specifics the co-pilot needs.
// ---------------------------------------------------------------------------

/** What was compared, captured when the DE was run. */
export interface DEComparison {
  a: string;
  b: string;
  /** e.g. "cell_type = CD14 Mono" when the comparison was restricted. */
  scope?: string;
  /** Between groups of a column (vs a cell selection against the rest). */
  betweenGroups: boolean;
  /** Between groups: the column `a` and `b` are values of. */
  column?: string;
}

const num = (n: number | null | undefined) => (n ?? 0).toLocaleString("en-US");

/** One-line description of the comparison and the test behind it. */
/** The significant genes (adjusted p < 0.05) of a result that follow sex itself. */
export function significantSexLinked(r: DEResponse): string[] {
  const flagged = new Set(r.sex_linked ?? []);
  if (!flagged.size) return [];
  return r.genes.filter((g) => flagged.has(g.gene) && g.pval_adj != null && g.pval_adj < 0.05).map((g) => g.gene);
}

/** Tooltip of a sex-linked gene's badge: stronger when the sides' samples differ in sex. */
export function sexLinkedTitle(r: DEResponse): string {
  const base = "Sex-linked gene (XIST, TSIX or Y chromosome): its level follows the samples' sex.";
  if (r.sex?.adjusted) return `${base} Sex is a covariate in this design, so it is adjusted for.`;
  if (r.sex) return `${base} The sides' samples differ in sex, so read this difference as sex, not the comparison.`;
  return `${base} Read it as the comparison's only if the sides balance in sex (random splits of one condition's donors put these genes among the hits when they do not).`;
}

export function describeComparison(c: DEComparison, r: DEResponse): string {
  let text = describeTest(c, r);
  // The co-pilot must not read a batch difference as biology...
  if (r.confounding) text += `. Caution: ${r.confounding.message}`;
  for (const w of r.technology_warnings ?? []) text += `. Caution: ${w.replace(/\.$/, "")}`;
  // ... nor sex-linked genes as the condition's.
  if (r.sex) text += `. Caution: ${r.sex.message.replace(/\.$/, "")}`;
  const sexGenes = significantSexLinked(r);
  if (sexGenes.length)
    text += `. Sex-linked genes among the significant (follow the samples' sex${r.sex ? "" : "; sex balance between the sides not known here"}): ${sexGenes.slice(0, 8).join(", ")}`;
  // ... nor a shift in which cells each side holds as a change within cells.
  const mix = compositionCautionForCopilot(r.composition);
  if (mix) text += `. Caution (composition by ${r.composition!.column}): ${mix.replace(/\.$/, "")}`;
  // ... nor a difference in RNA content as down-regulation.
  const size = r.transcriptome_size;
  if (size?.caution) text += `. Caution: ${sizeCautionForCopilot(size, c.a, c.b)}`;
  return text;
}

/** The cell-level tests as a sentence names them (Wilcoxon otherwise). */
const COPILOT_TEST_NAMES: Record<string, string> = { "t-test": "Welch t-test", logreg: "logistic regression" };

function describeTest(c: DEComparison, r: DEResponse): string {
  const where = c.scope ? ` within ${c.scope}` : "";
  const cells = `${num(r.n_selected)} vs ${num(r.n_rest)} cells`;
  if (r.method === "pseudobulk") {
    const paired = r.design?.includes("+") ? ", paired by donor" : "";
    return (
      `${c.a} vs ${c.b}${where}, ${methodLabel(r.method, r)} over ${r.n_samples_a} vs ` +
      `${r.n_samples_b} donors (column ${r.replicate_key}${paired}; ${cells})`
    );
  }
  // Between groups, say how far a cell-level test can be trusted.
  const caveat = !c.betweenGroups
    ? ""
    : r.underreplicated
      ? "; under-replicated, so p-values are optimistic"
      : "; p-values are optimistic if the groups also differ by donor";
  // A gene left out by the prefilter was not tested, which is not "no difference".
  const genes = r.min_pct
    ? `; ${num(r.n_genes_tested)} genes detected in at least ${formatPct(r.min_pct)} of either group tested`
    : "";
  const noP = hasPValues(r) ? "" : "; no p-values, genes ranked by coefficient";
  const caveatShown = hasPValues(r) ? caveat : "";
  const test = COPILOT_TEST_NAMES[r.method ?? ""] ?? "Wilcoxon";
  return `${c.a} vs ${c.b}${where}, cell-level ${test} (${cells}${genes}${noP}${caveatShown})`;
}

/** Question about one gene of a DE result. */
export function deGeneQuestion(c: DEComparison, r: DEResponse, g: DEGene): string {
  const higher = g.logfoldchange >= 0 ? c.a : c.b;
  const evidence =
    g.pval_adj != null
      ? `adjusted p ${formatPValue(g.pval_adj)}`
      : `logistic regression coefficient ${(g.stat ?? 0).toFixed(3)} (no p-value)`;
  return (
    `In a differential-expression comparison of ${describeComparison(c, r)}, ${g.gene} has ` +
    `log2 fold change ${g.logfoldchange.toFixed(2)} (higher in ${higher}), ${evidence}. ` +
    `What is ${g.gene}, and what could this difference mean biologically?`
  );
}

/** Question about a whole DE result: its most significant genes on each side. */
export function deResultQuestion(
  c: DEComparison,
  r: DEResponse,
  significant: DEGene[],
  fcThreshold: number,
  maxPerSide = 12,
): string {
  const up = significant.filter((g) => g.logfoldchange > 0).slice(0, maxPerSide);
  const down = significant.filter((g) => g.logfoldchange < 0).slice(0, maxPerSide);
  const list = (gs: DEGene[]) => (gs.length ? gs.map((g) => g.gene).join(", ") : "none");
  if (!hasPValues(r)) {
    return (
      `I ran differential expression: ${describeComparison(c, r)}. ` +
      `${num(significant.length)} of ${num(r.genes.length)} genes have |log2FC| >= ${fcThreshold} ` +
      `and a coefficient of the same sign. Largest coefficients higher in ${c.a}: ${list(up)}. ` +
      `Largest coefficients higher in ${c.b}: ${list(down)}. ` +
      `What biological programmes or cell states do these differences suggest, and what should I check next?`
    );
  }
  return (
    `I ran differential expression: ${describeComparison(c, r)}. ` +
    `${num(significant.length)} of ${num(r.genes.length)} genes pass adjusted p <= 0.05 and ` +
    `|log2FC| >= ${fcThreshold}. Most significant higher in ${c.a}: ${list(up)}. ` +
    `Most significant higher in ${c.b}: ${list(down)}. ` +
    `What biological programmes or cell states do these differences suggest, and what should I check next?`
  );
}
