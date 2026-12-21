import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen } from "@testing-library/react";
import type { ClusterQc, ClusterQcReport } from "@/api/qc";

const { getClusterQc } = vi.hoisted(() => ({ getClusterQc: vi.fn() }));
vi.mock("@/api/qc", () => ({ getClusterQc }));

import { ClusterQcTable, askQuestion } from "./ClusterQcTable";

function row(group: string, extra: Partial<ClusterQc> = {}): ClusterQc {
  return {
    group, n_cells: 9000, fraction: 0.03, median_genes: 1400, median_counts: 4200,
    median_pct_mt: 0.1, median_pct_ribo: 5, doublet_fraction: null, median_doublet_score: null,
    flags: [], reasons: [], ...extra,
  };
}

const REASON =
  "One gene sets it apart: GENE1 is detected in 100% of its cells and 1.6% of the other cells, and no other gene " +
  "comes close (next: GENE2, 65% vs 36%). It may be cells of a neighbouring type split on one gene: check it with " +
  "the merge check.";

describe("ClusterQcTable one-gene flag", () => {
  beforeEach(() => getClusterQc.mockReset());

  it("names the gene on the chip, with the reason and the flag's help (QA-14: T cells split by one gene)", async () => {
    const twelve = row("12", { flags: ["one_gene"], reasons: [REASON], one_gene: "GENE1",
      one_gene_detection: [1.0, 0.016], one_gene_next: "GENE2", one_gene_next_detection: [0.65, 0.36] });
    const report: ClusterQcReport = {
      column: "leiden", n_cells: 355000, n_groups: 2, metrics: ["genes", "counts", "pct_mt"],
      typical: { median_genes: 1400, median_counts: 4200, median_pct_mt: 0.1 },
      clusters: [row("0"), twelve], computed_on_demand: false, note: "",
      flag_help: { one_gene: "One gene sets it apart: run the merge check." },
    };
    getClusterQc.mockResolvedValue(report);
    render(<ClusterQcTable datasetId="d1" />);
    const chip = await screen.findByText("Led by one gene: GENE1");
    expect(chip).toHaveAttribute("title", REASON);
    expect(screen.getAllByText(REASON).length).toBeGreaterThan(0);
    expect(screen.getByText("One gene sets it apart: run the merge check.")).toBeInTheDocument();
    expect(askQuestion("leiden", twelve)).toContain("flagged as led by one gene. One gene sets it apart");
  });
});
