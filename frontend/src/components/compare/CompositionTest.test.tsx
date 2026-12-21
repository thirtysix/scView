import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { CompositionResult } from "@/api/composition";
import type { DatasetInfo } from "@/api/types";

const { testComposition, getDataset, downloadCsv } = vi.hoisted(() => ({
  testComposition: vi.fn(),
  getDataset: vi.fn(),
  downloadCsv: vi.fn(),
}));
vi.mock("@/api/composition", () => ({ testComposition }));
vi.mock("@/api/datasets", () => ({ getDataset }));
vi.mock("@/lib/csv", () => ({ downloadCsv }));
vi.mock("@/components/plots/Plot", () => ({ default: () => <div data-testid="plot" /> }));

import { CompositionTest } from "./CompositionTest";

const KANG_INFO: DatasetInfo = {
  id: "kang",
  name: "Kang",
  filename: "kang.h5ad",
  n_cells: 13836,
  n_genes: 14053,
  status: "ready",
  available_embeddings: [],
  obs_columns: [
    { name: "n_counts", dtype: "float64", n_unique: 3413 },
    { name: "orig_ident", dtype: "category", n_unique: 2, values: ["CTRL", "STIM"] },
    { name: "stim", dtype: "category", n_unique: 2, values: ["CTRL", "STIM"] },
    { name: "cluster", dtype: "category", n_unique: 3, values: ["B", "CD14 Mono", "pDC"] },
    { name: "Donor", dtype: "category", n_unique: 8 },
  ],
  created_at: "2026-10-17T00:00:00Z",
};

const RESULT: CompositionResult = {
  condition_key: "stim",
  sample_key: "Donor",
  sample_key_detected: true,
  group_key: "cluster",
  conditions: ["CTRL", "STIM"],
  reference: "CTRL",
  transform: "logit",
  robust: true,
  n_outliers: 0,
  tested: true,
  design: "paired",
  test: "moderated t",
  df_residual: 7,
  df_prior: 2.06,
  n_samples: { CTRL: 8, STIM: 8 },
  n_cells: { CTRL: 6573, STIM: 7263 },
  n_significant: 1,
  fdr_threshold: 0.05,
  n_significant_cell_level: 3,
  groups: [
    { group: "B", props: { CTRL: 0.064, STIM: 0.072 }, n_cells: { CTRL: 420, STIM: 530 },
      fold_change: 1.13, stat: 1.87, pval: 0.094, fdr: 0.14, df_prior: 2.06,
      paired_test: { n_pairs: 8, mean_diff: 0.82, wilcoxon_p: 0.0390625, ttest_p: 0.0651, caution: null } },
    { group: "CD14 Mono", props: { CTRL: 0.35, STIM: 0.3 }, n_cells: { CTRL: 2300, STIM: 1925 },
      fold_change: 0.86, stat: -3.82, pval: 0.004, fdr: 0.012, df_prior: 2.06,
      paired_test: { n_pairs: 8, mean_diff: -4.9, wilcoxon_p: 0.0078125, ttest_p: 0.004, caution: null } },
    { group: "pDC", props: { CTRL: 0.0057, STIM: 0.0108 }, n_cells: { CTRL: 38, STIM: 78 },
      fold_change: 1.91, stat: 1.14, pval: 0.28, fdr: 0.28, df_prior: 2.06,
      paired_test: { n_pairs: 8, mean_diff: 0.5, wilcoxon_p: 0.25, ttest_p: 0.3, caution: null } },
  ],
  samples: [
    { sample: "SNG-101", condition: "CTRL", n_cells: 498, props: [0.06, 0.35, 0.005] },
    { sample: "SNG-101", condition: "STIM", n_cells: 708, props: [0.07, 0.3, 0.01] },
  ],
  warnings: [],
  notes: [],
  dropped_samples: [],
  pairing: { paired: true, n_pairs: 8, conditions: ["CTRL", "STIM"] },
};

describe("CompositionTest", () => {
  beforeEach(() => {
    testComposition.mockReset().mockResolvedValue(RESULT);
    getDataset.mockReset();
    downloadCsv.mockReset();
  });

  it("tests the condition-like column by the cell types, with the donors detected", async () => {
    render(<CompositionTest datasetId="kang" info={KANG_INFO} />);
    expect(await screen.findByText("1 of 3 groups shift (FDR < 0.05)")).toBeInTheDocument();
    expect(testComposition).toHaveBeenCalledTimes(1);
    expect(testComposition).toHaveBeenCalledWith("kang", {
      condition_key: "stim",
      group_key: "cluster",
      transform: "logit",
    });
    expect(screen.getByLabelText("Sample column")).toHaveDisplayValue("Auto (Donor)");
    // Best first, the shifted one marked; fold change as a ratio.
    const rows = screen.getAllByRole("row").slice(1);
    expect(rows[0]!.textContent).toContain("CD14 Mono");
    expect(rows[0]!.textContent).toContain("×0.86");
    expect(screen.getByText(/paired by Donor \(CTRL 8, STIM 8 samples\)/)).toBeInTheDocument();
    // The cell-level caution carries this result's own numbers.
    expect(screen.getByText(/would call 3 of 3 groups significant/)).toBeInTheDocument();
    expect(screen.getByTestId("plot")).toBeInTheDocument();
  });

  it("re-tests with a chosen sample column, a subset and a reference", async () => {
    const info = {
      ...KANG_INFO,
      obs_columns: [
        ...KANG_INFO.obs_columns.filter((c) => c.name !== "stim"),
        { name: "stim", dtype: "category", n_unique: 3, values: ["CTRL", "IFN", "LPS"] },
      ],
    };
    render(<CompositionTest datasetId="kang" info={info} />);
    await screen.findByText("1 of 3 groups shift (FDR < 0.05)");
    fireEvent.change(screen.getByLabelText("Sample column"), { target: { value: "Donor" } });
    await waitFor(() =>
      expect(testComposition).toHaveBeenLastCalledWith("kang", expect.objectContaining({ sample_key: "Donor" })),
    );
    fireEvent.click(screen.getByRole("button", { name: "LPS" }));
    await waitFor(() =>
      expect(testComposition).toHaveBeenLastCalledWith(
        "kang", expect.objectContaining({ conditions: ["CTRL", "IFN"] })),
    );
    fireEvent.change(screen.getByLabelText("Reference condition"), { target: { value: "IFN" } });
    await waitFor(() =>
      expect(testComposition).toHaveBeenLastCalledWith("kang", expect.objectContaining({ reference: "IFN" })),
    );
  });

  it("tests within a subset and leaves samples out", async () => {
    const info = {
      ...KANG_INFO,
      obs_columns: [
        ...KANG_INFO.obs_columns.filter((c) => c.name !== "Donor"),
        { name: "Donor", dtype: "category", n_unique: 3, values: ["SNG-101", "SNG-107", "SNG-1015"] },
        { name: "lineage", dtype: "category", n_unique: 2, values: ["Lymphoid", "Myeloid"] },
      ],
    };
    render(<CompositionTest datasetId="kang" info={info} />);
    await screen.findByText("1 of 3 groups shift (FDR < 0.05)");
    fireEvent.change(screen.getByLabelText("Subset column"), { target: { value: "lineage" } });
    fireEvent.change(screen.getByLabelText("Subset value"), { target: { value: "Myeloid" } });
    await waitFor(() =>
      expect(testComposition).toHaveBeenLastCalledWith(
        "kang", expect.objectContaining({ within_column: "lineage", within_value: "Myeloid" })),
    );
    fireEvent.change(screen.getByLabelText("Leave out a sample"), { target: { value: "SNG-107" } });
    await waitFor(() =>
      expect(testComposition).toHaveBeenLastCalledWith(
        "kang", expect.objectContaining({ exclude_samples: ["SNG-107"] })),
    );
    fireEvent.click(screen.getByRole("button", { name: "SNG-107 ×" }));
    await waitFor(() =>
      expect(testComposition).toHaveBeenLastCalledWith("kang", expect.not.objectContaining({ exclude_samples: expect.anything() })),
    );
  });

  it("shows proportions only, with the warning, when a condition has one sample", async () => {
    testComposition.mockResolvedValue({
      ...RESULT,
      tested: false,
      design: null,
      test: null,
      sample_key: "orig_ident",
      sample_key_detected: false,
      n_samples: { CTRL: 1, STIM: 1 },
      n_significant: 0,
      n_significant_cell_level: null,
      groups: RESULT.groups.map((g) => ({ ...g, stat: null, pval: null, fdr: null, df_prior: null })),
      warnings: ["CTRL: 1, STIM: 1 sample(s) of 'orig_ident': a test needs at least 2 per condition."],
    });
    render(<CompositionTest datasetId="kang" info={KANG_INFO} />);
    expect(await screen.findByText("Proportions by cluster (not tested)")).toBeInTheDocument();
    const alerts = screen.getAllByRole("alert").map((a) => a.textContent);
    expect(alerts[0]).toContain("at least 2 per condition");
    // The per-sample plot warns that one point per condition is no distribution.
    expect(alerts[1]).toContain("Fewer than 3 donors (CTRL: 1, STIM: 1)");
    expect(screen.getByText(/read these differences as descriptive/)).toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: "FDR" })).toBeNull();
  });

  it("sends the design and variance choices, and shows the auto design", async () => {
    render(<CompositionTest datasetId="kang" info={KANG_INFO} />);
    await screen.findByText("1 of 3 groups shift (FDR < 0.05)");
    expect(screen.getByLabelText("Design")).toHaveDisplayValue("Auto (paired)");
    fireEvent.change(screen.getByLabelText("Design"), { target: { value: "unpaired" } });
    await waitFor(() =>
      expect(testComposition).toHaveBeenLastCalledWith("kang", expect.objectContaining({ paired: false })),
    );
    fireEvent.change(screen.getByLabelText("Variance moderation"), { target: { value: "plain" } });
    await waitFor(() =>
      expect(testComposition).toHaveBeenLastCalledWith(
        "kang", expect.objectContaining({ paired: false, robust: false })),
    );
    // A new sample column: pairing back to auto.
    fireEvent.change(screen.getByLabelText("Sample column"), { target: { value: "Donor" } });
    await waitFor(() => expect(screen.getByLabelText("Design")).toHaveValue("auto"));
    const last = testComposition.mock.calls.at(-1)![1];
    expect(last).not.toHaveProperty("paired");
  });

  it("sends a covariate and says it was adjusted for", async () => {
    const info = {
      ...KANG_INFO,
      obs_columns: [...KANG_INFO.obs_columns, { name: "sex", dtype: "category", n_unique: 2, values: ["F", "M"] }],
    };
    render(<CompositionTest datasetId="kang" info={info} />);
    await screen.findByText("1 of 3 groups shift (FDR < 0.05)");
    const pick = screen.getByLabelText("Composition covariate");
    // Not the condition, groups or replicate column.
    const offered = Array.from((pick as HTMLSelectElement).options).map((o) => o.value);
    expect(offered).toContain("sex");
    expect(offered).not.toContain("stim");
    expect(offered).not.toContain("Donor");
    testComposition.mockResolvedValue({ ...RESULT, covariates: ["sex"], covariate_notes: ["'sex' note."] });
    fireEvent.change(pick, { target: { value: "sex" } });
    await waitFor(() =>
      expect(testComposition).toHaveBeenLastCalledWith("kang", expect.objectContaining({ covariates: ["sex"] })),
    );
    expect(await screen.findByText(/Adjusted for sex\. 'sex' note\./)).toBeInTheDocument();
  });

  it("exports the table as CSV", async () => {
    render(<CompositionTest datasetId="kang" info={KANG_INFO} />);
    await screen.findByText("1 of 3 groups shift (FDR < 0.05)");
    fireEvent.click(screen.getByRole("button", { name: /CSV/ }));
    expect(downloadCsv).toHaveBeenCalledTimes(1);
    const [name, headers, rows] = downloadCsv.mock.calls[0]!;
    expect(name).toBe("composition_test_cluster_by_stim_kang.csv");
    expect(headers[0]).toBe("cluster");
    expect(rows[0][0]).toBe("CD14 Mono");
  });

  it("fetches the columns when it is not handed them (a joint dataset)", async () => {
    getDataset.mockResolvedValue({ ...KANG_INFO, id: "joint" });
    render(<CompositionTest datasetId="joint" defaultCondition="orig_ident" defaultGroup="cluster" />);
    await screen.findByText("1 of 3 groups shift (FDR < 0.05)");
    expect(getDataset).toHaveBeenCalledWith("joint");
    expect(testComposition).toHaveBeenCalledWith("joint", expect.objectContaining({ condition_key: "orig_ident" }));
  });

  it("reports a failed request", async () => {
    testComposition.mockRejectedValue(new Error("'stim' has fewer than two groups"));
    render(<CompositionTest datasetId="kang" info={KANG_INFO} />);
    expect(await screen.findByText("'stim' has fewer than two groups")).toBeInTheDocument();
  });
  it("plots one point per donor with the donors counted per condition", async () => {
    testComposition.mockResolvedValue({
      ...RESULT, pairing: { paired: false, n_pairs: 0, conditions: ["CTRL", "STIM"] },
    });
    render(<CompositionTest datasetId="kang" info={KANG_INFO} />);
    const caption = await screen.findByTestId("donor-caption");
    // RESULT has one donor (SNG-101) in each condition.
    expect(caption.textContent).toContain("One point per Donor (n = 1: CTRL 1, STIM 1)");
    expect(screen.getByRole("button", { name: "Panel per group" })).toBeInTheDocument();
  });

  it("draws paired donors as slope lines, says the moderated test blocked on the donor, and offers boxes", async () => {
    render(<CompositionTest datasetId="kang" info={KANG_INFO} />);
    const caption = await screen.findByTestId("donor-caption");
    expect(caption.textContent).toContain("One line per Donor (n = 1 donor, each in CTRL and STIM)");
    expect(caption.textContent).toContain("The moderated t-test above blocked on Donor (paired");
    const table = screen.getByTestId("paired-tests");
    expect(table.textContent).toContain("Wilcoxon signed-rank p");
    expect(table.textContent).toContain("-4.9 percentage points");
    expect(table.textContent).toContain("0.0078");
    fireEvent.click(screen.getByRole("button", { name: "Boxes" }));
    expect(screen.getByTestId("donor-caption").textContent).toContain("One point per Donor (n = 1: CTRL 1, STIM 1)");
    expect(screen.queryByTestId("paired-tests")).toBeNull();
  });

  it("keeps the boxes and the unpaired note when the donors do not recur", async () => {
    testComposition.mockResolvedValue({
      ...RESULT, design: "unpaired",
      pairing: { paired: false, n_pairs: 0, conditions: ["CTRL", "STIM"] },
      groups: RESULT.groups.map((g) => ({ ...g, paired_test: null })),
    });
    render(<CompositionTest datasetId="kang" info={KANG_INFO} />);
    const caption = await screen.findByTestId("donor-caption");
    expect(caption.textContent).toContain("One point per Donor");
    expect(caption.textContent).toContain("differ by more than the samples within a condition do");
    expect(screen.queryByRole("button", { name: "Boxes" })).toBeNull();
  });

  it("says a design blocked on the donor as blocked, in the design menu and under the plot", async () => {
    // QA round 14: covariates [donor_id] over donor x visit samples said "unpaired".
    testComposition.mockResolvedValue({
      ...RESULT, design: "blocked on donor_id", covariates: ["donor_id"],
      pairing: { paired: false, n_pairs: 0, conditions: ["CTRL", "STIM"], blocked_on: "donor_id" },
      groups: RESULT.groups.map((g) => ({ ...g, paired_test: null })),
    });
    render(<CompositionTest datasetId="kang" info={KANG_INFO} />);
    const caption = await screen.findByTestId("donor-caption");
    expect(caption.textContent).toContain("The moderated test above blocked on donor_id (a covariate");
    expect(screen.getByLabelText("Design")).toHaveDisplayValue("Auto (blocked on donor_id)");
  });

  it("says a sample column is needed instead of plotting conditions as samples", async () => {
    testComposition.mockResolvedValue({
      ...RESULT, sample_key: null, sample_key_detected: false, tested: false,
      samples: [
        { sample: "CTRL", condition: "CTRL", n_cells: 6573, props: [0.06, 0.35, 0.005] },
        { sample: "STIM", condition: "STIM", n_cells: 7263, props: [0.07, 0.3, 0.01] },
      ],
    });
    render(<CompositionTest datasetId="kang" info={KANG_INFO} />);
    expect((await screen.findByTestId("needs-sample")).textContent).toContain("need a sample or donor column");
    expect(screen.queryByTestId("donor-caption")).toBeNull();
  });

  it("tests a trend over the levels in the order set, and shows the change per step", async () => {
    const info = {
      ...KANG_INFO,
      obs_columns: [
        ...KANG_INFO.obs_columns.filter((c) => c.name !== "stim"),
        { name: "stim", dtype: "category", n_unique: 3, values: ["low", "high", "mid"] },
      ],
    };
    const trendResult: CompositionResult = {
      ...RESULT,
      conditions: ["low", "mid", "high"],
      reference: "low",
      test: "moderated t (linear trend)",
      trend: "linear",
      scores: null,
      design: "unpaired",
      pairing: { paired: false, n_pairs: 0, conditions: [] },
      n_samples: { low: 3, mid: 3, high: 3 },
      groups: RESULT.groups.map((g) => ({ ...g, props: { low: 0.1, mid: 0.2, high: 0.3 }, n_cells: { low: 1, mid: 1, high: 1 },
        fold_change: null, paired_test: null, ratio_per_step: 1.5, points_per_step: 10 })),
      samples: [],
    };
    render(<CompositionTest datasetId="kang" info={info} />);
    await screen.findByText("1 of 3 groups shift (FDR < 0.05)");
    testComposition.mockResolvedValue(trendResult);
    const before = testComposition.mock.calls.length;
    fireEvent.change(screen.getByLabelText("Condition order"), { target: { value: "trend" } });
    // Lead live check: the values in the column's own (here alphabetical) order were tested at once.
    // Nothing runs, and no result shows, until the order is set and confirmed.
    expect(await screen.findByTestId("trend-prompt")).toBeInTheDocument();
    expect(screen.queryByText(/groups shift|rise or fall/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Move mid earlier" }));
    expect(testComposition.mock.calls.length).toBe(before);
    fireEvent.click(screen.getByRole("button", { name: "Test trend" }));
    await waitFor(() =>
      expect(testComposition).toHaveBeenLastCalledWith("kang", expect.objectContaining({
        conditions: ["low", "mid", "high"], trend: "linear" })),
    );
    expect(testComposition.mock.lastCall![1]).not.toHaveProperty("reference");
    expect(await screen.findByText("1 of 3 groups rise or fall along low < mid < high (FDR < 0.05)")).toBeInTheDocument();
    expect(screen.getAllByText("×1.50 odds, +10.0 points")).toHaveLength(3);
    // A bend on a confirmed order re-runs; a new order hides the result until confirmed again.
    fireEvent.click(screen.getByLabelText("Also test a bend"));
    await waitFor(() =>
      expect(testComposition).toHaveBeenLastCalledWith("kang", expect.objectContaining({ trend: "linear+quadratic" })),
    );
    const n = testComposition.mock.calls.length;
    fireEvent.click(screen.getByRole("button", { name: "Move high earlier" }));
    expect(await screen.findByTestId("trend-prompt")).toBeInTheDocument();
    expect(screen.queryByText(/rise or fall/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Leave high out" }));
    expect(screen.getByText("A trend needs at least 3 levels.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Test trend" })).toBeDisabled();
    expect(testComposition.mock.calls.length).toBe(n);
  });
});
