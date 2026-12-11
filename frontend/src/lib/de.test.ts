import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it, expect } from "vitest";
import type { DEGene, DEResponse } from "@/api/de";
import type { ObsColumnInfo } from "@/api/types";
import {
  deEnrichmentQuery,
  deGeneQuestion,
  deResultQuestion,
  describeComparison,
  isSignificant,
  replicateColumns,
  sexLinkedTitle,
  significantSexLinked,
  suggestReplicateColumn,
  isAttributeColumn,
  ATTRIBUTE_WORDS,
  type DEComparison,
} from "./de";

const col = (name: string, n_unique: number, dtype = "category"): ObsColumnInfo => ({
  name,
  dtype,
  n_unique,
});

describe("replicateColumns", () => {
  it("keeps low-cardinality non-float columns that are not already in use", () => {
    const cols = [
      col("stim", 2),
      col("ind", 8, "int64"),
      col("cell_type", 13),
      col("total_counts", 5000, "float32"),
      col("barcode", 13836, "object"),
      col("constant", 1),
    ];
    expect(replicateColumns(cols, ["stim", "cell_type"]).map((c) => c.name)).toEqual(["ind"]);
  });
});

describe("suggestReplicateColumn", () => {
  it("never takes a donor attribute column as the person (QA round 11, CELLxGENE)", () => {
    const cols = [col("donor_age", 4), col("donor_cause_of_death", 3), col("donor_id", 16)];
    expect(suggestReplicateColumn(cols)).toBe("donor_id");
    expect(suggestReplicateColumn([col("donor_age", 4), col("sample_preservation_method", 2)])).toBe("");
    expect(suggestReplicateColumn([col("donor_split", 2), col("donor_id", 8)])).toBe("donor_id");
  });

  it("prefers a donor column over a sample column", () => {
    expect(suggestReplicateColumn([col("sample_id", 16), col("donor_id", 8)])).toBe("donor_id");
  });

  it("matches ind exactly, not inside other names", () => {
    expect(suggestReplicateColumn([col("kind", 3), col("ind", 8)])).toBe("ind");
    expect(suggestReplicateColumn([col("kind", 3), col("index_group", 4)])).toBe("");
  });

  it("never takes a re-sample flag, and ranks a 2-value sample column after one with 3 or more", () => {
    // QA round 13: Resample (Initial / Resample) beside donor_id (120) and sample_id (143).
    expect(suggestReplicateColumn([col("Resample", 2), col("sample_id", 143)])).toBe("sample_id");
    expect(suggestReplicateColumn([col("Resample", 2), col("Site", 3)])).toBe("");
    expect(suggestReplicateColumn([col("sample", 2), col("orig.ident", 12)])).toBe("orig.ident");
    expect(suggestReplicateColumn([col("donor", 2), col("sample", 2)])).toBe("donor");
    expect(suggestReplicateColumn([col("donor", 1), col("sample", 4)])).toBe("sample");
  });

  it("keeps two donors the unit beside any number of samples (review of v0.99)", () => {
    // A paired comparison is keyed by the donor, not by its donor x condition samples.
    expect(suggestReplicateColumn([col("sample", 4), col("donor", 2)])).toBe("donor");
    expect(suggestReplicateColumn([col("library_sample", 60), col("donor", 2)])).toBe("donor");
    expect(suggestReplicateColumn([col("sample_id", 8), col("patient", 2)])).toBe("patient");
  });

  it("never takes a column with about a value per cell", () => {
    const barcode = col("sample_barcode", 5000, "object");
    expect(suggestReplicateColumn([barcode, col("donor", 2)], 5000)).toBe("donor");
    expect(suggestReplicateColumn([barcode], 5000)).toBe("");
    expect(suggestReplicateColumn([col("sample_index", 3000), col("orig.ident", 6)], 4000)).toBe("orig.ident");
    // Two cells a value is still a sample (plates, tiny pilots); unknown cell count: no check.
    expect(suggestReplicateColumn([col("sample_well", 300)], 600)).toBe("sample_well");
    expect(suggestReplicateColumn([col("sample_well", 300)])).toBe("sample_well");
  });

  it("falls back to Seurat's orig.ident", () => {
    expect(suggestReplicateColumn([col("seurat_clusters", 10), col("orig.ident", 6)])).toBe(
      "orig.ident",
    );
    expect(suggestReplicateColumn([col("orig_ident", 6)])).toBe("orig_ident");
  });
});

const gene = (name: string, lfc: number, padj: number): DEGene => ({
  gene: name,
  logfoldchange: lfc,
  pval: padj / 10,
  pval_adj: padj,
});

const genes = [gene("ISG15", 4.2, 1e-30), gene("IFIT1", 3.9, 1e-20), gene("CCL2", -1.5, 0.001)];

const pseudobulkRes: DEResponse = {
  n_selected: 2100,
  n_rest: 1900,
  label: "STIM (CD14 Mono)",
  genes,
  replicate_key: "ind",
  method: "pseudobulk",
  n_samples_a: 8,
  n_samples_b: 8,
  design: "~ind + condition",
};

const groups: DEComparison = {
  a: "STIM",
  b: "CTRL",
  scope: "cell_type = CD14 Mono",
  betweenGroups: true,
};

describe("DE co-pilot questions", () => {
  it("describes a pseudobulk comparison with donors and pairing", () => {
    expect(describeComparison(groups, pseudobulkRes)).toBe(
      "STIM vs CTRL within cell_type = CD14 Mono, pseudobulk DESeq2 over 8 vs 8 donors " +
        "(column ind, paired by donor; 2,100 vs 1,900 cells)",
    );
  });

  it("flags cell-level between-groups results as optimistic, but not selection vs rest", () => {
    const wilcoxon: DEResponse = { n_selected: 40, n_rest: 60, label: "A", genes, underreplicated: true };
    expect(describeComparison({ a: "A", b: "B", betweenGroups: true }, wilcoxon)).toContain(
      "under-replicated, so p-values are optimistic",
    );
    expect(describeComparison({ a: "B cells", b: "rest", betweenGroups: false }, wilcoxon)).toBe(
      "B cells vs rest, cell-level Wilcoxon (40 vs 60 cells)",
    );
  });

  it("passes a sex difference between the sides on to the co-pilot", () => {
    const r: DEResponse = {
      n_selected: 40, n_rest: 60, label: "A", genes,
      sex: { kind: "imbalanced", message: "Sex differs between the sides (A: 0 female, 4 male; B: 2 female, 2 male).",
             sample_key: "donor", source: "metadata column 'sex'", a: { female: 0, male: 4 }, b: { female: 2, male: 2 } },
    };
    expect(describeComparison({ a: "A", b: "B", betweenGroups: true }, r)).toContain(
      ". Caution: Sex differs between the sides (A: 0 female, 4 male; B: 2 female, 2 male)",
    );
  });

  it("says which genes a prefiltered result tested", () => {
    const r: DEResponse = { n_selected: 40, n_rest: 60, label: "A", genes, min_pct: 0.1, n_genes_tested: 8123 };
    expect(describeComparison({ a: "B cells", b: "rest", betweenGroups: false }, r)).toBe(
      "B cells vs rest, cell-level Wilcoxon (40 vs 60 cells; 8,123 genes detected in at least 10% " +
        "of either group tested)",
    );
  });

  it("says which side a gene is higher in", () => {
    const q = deGeneQuestion(groups, pseudobulkRes, genes[2]!);
    expect(q).toContain("CCL2 has log2 fold change -1.50 (higher in CTRL), adjusted p 0.0010");
    expect(q).toContain("What is CCL2");
  });

  it("lists the top genes on each side of a result", () => {
    const q = deResultQuestion(groups, pseudobulkRes, genes, 1);
    expect(q).toContain("3 of 3 genes pass adjusted p <= 0.05 and |log2FC| >= 1");
    expect(q).toContain("higher in STIM: ISG15, IFIT1.");
    expect(q).toContain("higher in CTRL: CCL2.");
    expect(deResultQuestion(groups, pseudobulkRes, genes.slice(0, 2), 1)).toContain(
      "higher in CTRL: none.",
    );
  });
});

describe("describeComparison with confounding", () => {
  it("passes the batch warning to the co-pilot", () => {
    const r = {
      n_selected: 100, n_rest: 120, label: "STIM", genes: [], method: "wilcoxon" as const,
      confounding: {
        batch: "dataset", condition: "dataset", kind: "confounded" as const,
        message: "The two sides are different 'dataset' groups, i.e. different batches.",
      },
    };
    const text = describeComparison({ a: "STIM", b: "CTRL", betweenGroups: true }, r);
    expect(text).toContain("Caution: The two sides are different 'dataset' groups");
  });

  it("passes a one-sided technology warning to the co-pilot", () => {
    const r: DEResponse = {
      n_selected: 100, n_rest: 120, label: "DKD", genes: [], method: "wilcoxon",
      technology_warnings: ["'assay' value '10x 3' v3' is only in normal (37% of its cells)."],
    };
    const text = describeComparison({ a: "DKD", b: "normal", betweenGroups: true }, r);
    expect(text).toContain("Caution: 'assay' value '10x 3' v3' is only in normal (37% of its cells)");
    expect(text).not.toContain("cells).");
  });

  it("passes a transcriptome-size caution, and only a caution", () => {
    const size = {
      source: "X", median_a: 3000, median_b: 1000, ratio: 3, caution: true, threshold: 1.5,
      values_a: [], values_b: [],
    };
    const r: DEResponse = { n_selected: 60, n_rest: 60, label: "Mono", genes: [], transcriptome_size: size };
    const c = { a: "Mono", b: "T", betweenGroups: true, column: "cell_type" };
    expect(describeComparison(c, r)).toContain(
      ". Caution: median total counts differ 3.00x (Mono 3,000 vs T 1,000), so library-size " +
        "normalisation shifts fold changes of broadly expressed genes by about -1.58 log2",
    );
    const calm = { ...r, transcriptome_size: { ...size, median_a: 1100, ratio: 1.1, caution: false } };
    expect(describeComparison(c, calm)).not.toContain("Caution");
  });
});

describe("describeComparison with a composition shift", () => {
  const base: DEResponse = { n_selected: 1000, n_rest: 1000, label: "STIM", genes: [], method: "wilcoxon" };
  const c = { a: "STIM", b: "CTRL", betweenGroups: true, column: "stim" };
  it("passes the composition caution to the co-pilot", () => {
    const r: DEResponse = {
      ...base,
      composition: {
        column: "cell_type", label_a: "STIM", label_b: "CTRL", auto: true, n_a: 1000, n_b: 1000,
        groups: [], n_groups: 3, warn: true, note: null, threshold_points: 10, min_cells: 10,
        message: "Monocytes is 42% of STIM cells but 18% of CTRL cells (+24 points): genes specific to Monocytes will look like STIM vs CTRL differences.",
      },
    };
    expect(describeComparison(c, r)).toContain(
      ". Caution (composition by cell_type): Monocytes is 42% of STIM cells but 18% of CTRL cells (+24 points)",
    );
  });

  it("says nothing for a balanced check, or an older result without one", () => {
    const calm: DEResponse = {
      ...base,
      composition: {
        column: "cell_type", label_a: "STIM", label_b: "CTRL", auto: true, n_a: 1000, n_b: 1000,
        groups: [], n_groups: 3, warn: false, message: null, note: null, threshold_points: 10, min_cells: 10,
      },
    };
    expect(describeComparison(c, calm)).not.toContain("composition");
    expect(describeComparison(c, base)).not.toContain("Caution");
  });
});

describe("deEnrichmentQuery", () => {
  const res: DEResponse = {
    n_selected: 50,
    n_rest: 50,
    label: "STIM",
    genes: [
      gene("ISG15", 4.2, 1e-30),
      gene("IFIT1", 0.8, 1e-20), // significant p, but under the |log2FC| cut-off at 1
      gene("CCL2", -1.5, 0.001),
      gene("FOS", -2.0, 0.2), // big change, not significant
      gene("ACTB", 0, 1e-5),
    ],
  };

  it("splits the significant genes by direction, with every tested gene as background", () => {
    expect(deEnrichmentQuery(res, 0.05, 1)).toEqual({
      up: ["ISG15"],
      down: ["CCL2"],
      background: ["ISG15", "IFIT1", "CCL2", "FOS", "ACTB"],
    });
  });

  it("uses exactly the table's rule, so lowering the cut-off adds genes", () => {
    expect(deEnrichmentQuery(res, 0.05, 0.5).up).toEqual(["ISG15", "IFIT1"]);
    const table = res.genes.filter((g) => isSignificant(g, 0.05, 0.5) && g.logfoldchange !== 0);
    const q = deEnrichmentQuery(res, 0.05, 0.5);
    expect([...q.up, ...q.down].sort()).toEqual(table.map((g) => g.gene).sort());
  });

  it("puts a gene with no change in neither list", () => {
    const q = deEnrichmentQuery(res, 0.05, 0);
    expect(q.up).not.toContain("ACTB");
    expect(q.down).not.toContain("ACTB");
  });
});

describe("sex-linked genes", () => {
  const g = (gene: string, pval_adj: number): DEGene => ({ gene, logfoldchange: 2, pval: pval_adj / 10, pval_adj });
  const base: DEResponse = {
    n_selected: 4, n_rest: 4, label: "COVID-19 vs normal",
    genes: [g("XIST", 0.001), g("IFI27", 0.01), g("RPS4Y1", 0.2)],
    sex_linked: ["XIST", "RPS4Y1"],
  };
  it("names only the significant ones", () => {
    expect(significantSexLinked(base)).toEqual(["XIST"]);
    expect(significantSexLinked({ ...base, sex_linked: undefined })).toEqual([]);
  });
  it("tells the co-pilot, saying when the sex balance is unknown", () => {
    const c: DEComparison = { a: "COVID-19", b: "normal", scope: "all cells", betweenGroups: true };
    const text = describeComparison(c, base);
    expect(text).toContain("Sex-linked genes among the significant");
    expect(text).toContain("not known here");
    expect(text).toContain("XIST");
    expect(text).not.toContain("RPS4Y1");
  });
  it("words the badge by what is known about sex", () => {
    const sex = { kind: "unequal" as const, message: "m.", sample_key: "donor", source: "s", a: {}, b: {} };
    expect(sexLinkedTitle(base)).toContain("only if the sides balance");
    expect(sexLinkedTitle({ ...base, sex })).toContain("read this difference as sex");
    expect(sexLinkedTitle({ ...base, sex: { ...sex, adjusted: true } })).toContain("adjusted for");
  });
});

describe("isAttributeColumn", () => {
  const backend = resolve(__dirname, "../../../backend");
  const names = JSON.parse(
    readFileSync(resolve(backend, "tests/fixtures/replicate_column_names.json"), "utf8"),
  ) as {
    attribute: string[];
    person: string[];
    picks: { case: string; columns: [string, number][]; n_cells?: number; ranked: string[]; pick: string }[];
  };

  it("gives the backend's answer on the shared name list", () => {
    for (const n of names.attribute) expect(isAttributeColumn(n), n).toBe(true);
    for (const n of names.person) expect(isAttributeColumn(n), n).toBe(false);
  });

  it("pre-selects the column the backend ranks first (shared picks, QA round 13)", () => {
    expect(names.picks.length).toBeGreaterThan(12);
    for (const c of names.picks) {
      expect(suggestReplicateColumn(c.columns.map(([n, k]) => col(n, k)), c.n_cells), c.case).toBe(c.pick);
    }
  });

  it("holds the same attribute words as core/replicates.py", () => {
    const py = readFileSync(resolve(backend, "src/scview/core/replicates.py"), "utf8");
    const block = py.match(/ATTRIBUTE_WORDS = frozenset\(\(([\s\S]*?)\)\)/);
    expect(block).not.toBeNull();
    const words = [...(block?.[1] ?? "").matchAll(/"([a-z]+)"/g)].map((m) => m[1]);
    expect(new Set(words)).toEqual(new Set(ATTRIBUTE_WORDS));
  });
});
