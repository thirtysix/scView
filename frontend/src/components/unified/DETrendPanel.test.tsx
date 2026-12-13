import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { DEResponse } from "@/api/de";

const { computeDETrend, getPerDonorExpression } = vi.hoisted(() => ({
  computeDETrend: vi.fn(),
  getPerDonorExpression: vi.fn(),
}));
vi.mock("@/api/de", () => ({ computeDETrend }));
vi.mock("@/api/donors", () => ({ getPerDonorExpression }));
vi.mock("@/components/unified/DEEnrichment", () => ({ DEEnrichment: () => <div data-testid="enrichment" /> }));
vi.mock("@/components/plots/Plot", () => ({ default: () => <div data-testid="plot" /> }));

import { DETrendPanel, trendRows } from "./DETrendPanel";

const RESULT: DEResponse = {
  n_selected: 300,
  n_rest: 0,
  label: "low < mid < high (A)",
  method: "pseudobulk",
  pb_method: "voom",
  design: "~low < mid < high (ordered)",
  n_genes_tested: 40,
  result_id: "r1",
  technology_warnings: ["'Site' and the levels coincide in part (low: 3 of 3 'donor' values are 'siteA')."],
  genes: [
    { gene: "UP1", logfoldchange: 0.8, pval: 1e-6, pval_adj: 1e-4 },
    { gene: "DOWN1", logfoldchange: -0.5, pval: 1e-4, pval_adj: 0.01 },
    { gene: "FLAT", logfoldchange: 0.01, pval: 0.9, pval_adj: 0.95 },
  ],
  trend: {
    levels: ["low", "mid", "high"],
    scores: null,
    n_samples: { low: 3, mid: 3, high: 3 },
    n_cells: { low: 100, mid: 100, high: 100 },
    n_donors: 9,
    paired: false,
    effect: "log2 change per level step",
  },
} as DEResponse;

const props = {
  datasetId: "d1",
  column: "dose",
  values: ["high", "low", "mid"],
  withinCol: "cluster",
  withinVal: "A",
  replicateKey: "donor",
  covariates: [],
  selectCls: "",
  onGeneClick: vi.fn(),
  onScoreGeneSet: vi.fn(),
};

describe("DETrendPanel", () => {
  beforeEach(() => {
    computeDETrend.mockReset().mockResolvedValue(RESULT);
    getPerDonorExpression.mockReset().mockResolvedValue({
      value_label: "log2(CPM + 1)",
      points: [
        { group: "A", condition: "low", sample: "d1", n_cells: 30, value: 1 },
        { group: "A", condition: "high", sample: "d2", n_cells: 30, value: 3 },
        { group: "B", condition: "low", sample: "d1", n_cells: 30, value: 9 },
      ],
    });
  });

  it("counts the genes that rise and fall below adjusted p 0.05", () => {
    const t = trendRows(RESULT);
    expect([t.rising, t.falling]).toEqual([1, 1]);
    expect(t.rows.map((g) => g.gene)).toEqual(["UP1", "DOWN1"]);
  });

  it("tests the levels in the order set, then plots a picked gene's donors per level", async () => {
    render(<DETrendPanel {...props} />);
    // Lead live check: nothing runs on the column's own (often alphabetical) order; only the button does.
    expect(computeDETrend).not.toHaveBeenCalled();
    // The column's own order first; voom and edgeR QL only.
    expect(screen.getByRole("option", { name: "edgeR QL" })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /DESeq2/ })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Move low earlier" }));
    fireEvent.click(screen.getByRole("button", { name: "Move mid earlier" }));
    fireEvent.click(screen.getByRole("button", { name: "Compute trend" }));
    await waitFor(() =>
      expect(computeDETrend).toHaveBeenCalledWith("d1", {
        split_by: "dose",
        levels: ["low", "mid", "high"],
        replicate_key: "donor",
        pb_method: "voom",
        within_column: "cluster",
        within_value: "A",
      }),
    );
    expect(await screen.findByText("1 genes rise and 1 fall along low < mid < high (adj. p < 0.05)")).toBeInTheDocument();
    expect(screen.getByRole("alert").textContent).toContain("coincide in part");
    expect(screen.queryByText("FLAT")).toBeNull();
    fireEvent.click(screen.getByText("UP1"));
    await waitFor(() =>
      expect(getPerDonorExpression).toHaveBeenCalledWith("d1", {
        gene: "UP1", groupby: "cluster", condition: "dose", sample: "donor", method: "cpm" }),
    );
    expect(await screen.findByTestId("plot")).toBeInTheDocument();
    expect(screen.getByTestId("enrichment")).toBeInTheDocument();
  });

  it("does not run with fewer than three levels", () => {
    render(<DETrendPanel {...props} />);
    fireEvent.click(screen.getByRole("button", { name: "Leave mid out" }));
    expect(screen.getByText("A trend needs at least 3 levels.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Compute trend" })).toBeDisabled();
  });

  it("hides a result once the order changes, until Compute trend runs on the new one", async () => {
    render(<DETrendPanel {...props} values={["low", "mid", "high"]} />);
    fireEvent.click(screen.getByRole("button", { name: "Compute trend" }));
    expect(await screen.findByTestId("de-trend-result")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Move high earlier" }));
    expect(screen.queryByTestId("de-trend-result")).toBeNull();
    expect(computeDETrend).toHaveBeenCalledTimes(1);
  });
});
