import { describe, it, expect } from "vitest";
import {
  DEFAULT_MIN_PCT,
  describeGeneFilter,
  describeNotableDropped,
  describePrefilter,
  detectionBins,
  formatPct,
  genesPassing,
  minPctChoices,
  MIN_PCT_CHOICES,
} from "./deDetection";

/** A 0.01 % grid histogram with `n` genes at each of the given fractions. */
function hist(at: Record<number, number>): number[] {
  const h = new Array<number>(10_001).fill(0);
  for (const [frac, n] of Object.entries(at)) h[Math.floor(Number(frac) * 10_000)]! += n;
  return h;
}

describe("genesPassing", () => {
  const h = hist({ 0: 7, 0.005: 3, 0.05: 2, 0.0999: 4, 0.1: 5, 0.25: 1, 1: 6 });

  it("counts the genes at or above a cut-off, exactly on the grid", () => {
    expect(genesPassing(h, 0)).toBe(28);
    expect(genesPassing(h, 0.01)).toBe(18);
    expect(genesPassing(h, 0.05)).toBe(18);
    expect(genesPassing(h, 0.1)).toBe(12); // 9.99% stays out, exactly 10% is in
    expect(genesPassing(h, 0.25)).toBe(7);
    expect(genesPassing(h, 1)).toBe(6);
  });
});

describe("detectionBins", () => {
  it("regroups the grid into log bins, with the genes under 0.1 % apart", () => {
    const b = detectionBins(hist({ 0: 7, 0.0005: 2, 0.001: 1, 0.01: 3, 0.1: 4, 1: 5 }));
    expect(b.counts).toHaveLength(30);
    expect(b.below).toBe(9);
    expect(b.lo[0]).toBeCloseTo(-3);
    expect(b.counts[0]).toBe(1); // 0.1 % opens the first bin
    expect(b.counts[10]).toBe(3); // 1 %
    expect(b.counts[20]).toBe(4); // 10 %
    expect(b.counts[29]).toBe(5); // all cells land in the last bin
    expect(b.counts.reduce((s, c) => s + c, 0) + b.below).toBe(22);
  });
});

describe("cut-off labels", () => {
  it("formats fractions and offers Seurat's defaults", () => {
    expect([formatPct(0.1), formatPct(0.025), formatPct(0.001), formatPct(1)]).toEqual(["10%", "2.5%", "0.1%", "100%"]);
    expect(MIN_PCT_CHOICES.map((c) => c.value)).toEqual([0, 0.01, 0.05, 0.1, 0.25]);
    expect(MIN_PCT_CHOICES.find((c) => c.value === DEFAULT_MIN_PCT)!.label).toMatch(/1% of either group \(Seurat v5\)/);
    expect(MIN_PCT_CHOICES.find((c) => c.value === 0.1)!.label).toMatch(/10% of either group \(Seurat v4\)/);
    expect(MIN_PCT_CHOICES[0]!.label).toMatch(/no detection cut-off/);
  });

  it("keeps a restored cut-off that is not one of the choices", () => {
    expect(minPctChoices(0.1)).toBe(MIN_PCT_CHOICES);
    expect(minPctChoices(0.02).map((c) => c.value)).toEqual([0, 0.01, 0.02, 0.05, 0.1, 0.25]);
  });
});

describe("describePrefilter", () => {
  it("says what was tested and what was left out", () => {
    expect(describePrefilter({ min_pct: 0.1, n_genes_tested: 8123, n_genes_skipped: 5930 })).toBe(
      "8,123 genes tested; 5,930 detected in under 10% of the cells of both groups were left out.",
    );
    expect(describePrefilter({ min_pct: 0, n_genes_tested: 14053, n_genes_skipped: 0 })).toMatch(
      /^All 14,053 genes tested \(no detection cut-off\)/,
    );
    expect(describePrefilter({ min_pct: null, n_genes_tested: 500, n_genes_skipped: 0 })).toMatch(/scaled/);
    expect(describePrefilter({})).toBe(""); // an older backend
  });
});

describe("describeGeneFilter", () => {
  it("names each filter's dropped genes (Kang DC STIM vs CTRL)", () => {
    const f = {
      n_genes: 14053, n_tested: 1250,
      rule: "tested when it has at least 10 counts in at least 7 of the 15 donor samples (the smaller side's number)",
      dropped: { low_counts: 12803, gene_cap: 0, not_fit: 0 },
    };
    expect(describeGeneFilter(f)).toBe(
      "1,250 of 14,053 genes tested; not tested: 12,803 with too few counts (a gene needs at least 10 counts in " +
        "at least 7 of the 15 donor samples).",
    );
    expect(describeGeneFilter({ ...f, n_tested: 19998, dropped: { low_counts: 0, gene_cap: 500, not_fit: 2 } })).toBe(
      "19,998 of 14,053 genes tested; not tested: 500 past the 20,000-gene cap (fewest counts); 2 the model could not estimate.",
    );
    expect(describeGeneFilter({ ...f, n_tested: 14053, dropped: { low_counts: 0, gene_cap: 0, not_fit: 0 } })).toBe(
      "All 14,053 genes tested.",
    );
    expect(describeGeneFilter(undefined)).toBe("");
  });

  it("keeps the large-cohort rule's reason out of the line (22 vs 23 donors: 19 samples, not 22)", () => {
    const f = {
      n_genes: 24245, n_tested: 9000,
      rule:
        "tested when it has at least 10 counts in at least 19 of the 45 donor samples (the smaller side has 22; " +
        "above 10 the rule is 10 + 0.7 x the rest = 18.4, as edgeR's filterByExpr)",
      dropped: { low_counts: 15245, gene_cap: 0, not_fit: 0 },
    };
    expect(describeGeneFilter(f)).toBe(
      "9,000 of 24,245 genes tested; not tested: 15,245 with too few counts (a gene needs at least 10 counts in " +
        "at least 19 of the 45 donor samples).",
    );
  });
});

describe("describeNotableDropped", () => {
  const gene = (name: string, a: [number, number], b: [number, number]) => ({
    gene: name, higher_in: "severe", samples_with_counts: { severe: a, healthy: b }, reason: "r",
  });
  const f = {
    n_genes: 100, n_tested: 60, rule: "r", dropped: { low_counts: 40, gene_cap: 0, not_fit: 0 },
  };

  it("names the dropped genes that are on in one side and off in the other", () => {
    const notable = [gene("IFI27", [15, 22], [0, 23]), gene("SIGLEC1", [14, 22], [1, 23])];
    expect(describeNotableDropped({ ...f, n_notable: 2, notable })).toBe(
      "Not tested, yet with 10+ counts in far more donor samples of one side: IFI27 (severe 15 of 22, healthy 0 of 23); " +
        "SIGLEC1 (severe 14 of 22, healthy 1 of 23).",
    );
  });

  it("names five and counts the rest; says nothing when there are none or the server is older", () => {
    const notable = Array.from({ length: 6 }, (_, i) => gene(`G${i}`, [9, 12], [0, 12]));
    expect(describeNotableDropped({ ...f, n_notable: 31, notable })).toMatch(/G4 \(severe 9 of 12, healthy 0 of 12\) and 26 more\.$/);
    expect(describeNotableDropped({ ...f, n_notable: 0, notable: [] })).toBe("");
    expect(describeNotableDropped(f)).toBe("");
    expect(describeNotableDropped(null)).toBe("");
  });
});
