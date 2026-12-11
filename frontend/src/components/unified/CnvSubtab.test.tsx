import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import type { CnvHeatmap, CnvSummary } from "@/api/cnv";
import type { DatasetInfo } from "@/api/types";

const api = vi.hoisted(() => ({
  getCnv: vi.fn(),
  getCnvHeatmap: vi.fn(),
  runCnv: vi.fn(),
  setCnvTumour: vi.fn(),
}));
vi.mock("@/api/cnv", async (orig) => ({ ...(await orig<typeof import("@/api/cnv")>()), ...api }));
const refresh = vi.hoisted(() => vi.fn(async () => ({})));
vi.mock("@/hooks/useDatasetRefresh", () => ({ useDatasetRefresh: () => refresh }));
vi.mock("@/components/plots/Plot", () => ({
  default: ({ data }: { data: { type: string; z?: number[][]; name?: string }[] }) => (
    <div data-testid="plot">
      {data.map((t) => (t.type === "heatmap" ? `heatmap:${t.z?.length}x${t.z?.[0]?.length}` : `${t.type}:${t.name}`)).join(";")}
    </div>
  ),
}));

import { CnvSubtab } from "./CnvSubtab";
import { hoverTip, unhover } from "@/test/hoverTip";
import { useDatasetStore } from "@/stores/datasetStore";
import { useCnvRunStore } from "@/stores/cnvRunStore";
import { useSettingsStore } from "@/stores/settingsStore";

const DEFAULTS = {
  window: 100, step: 10, exclude: ["chrY", "chrMT"], min_frac: 0.01, threshold: 1.5, min_window: 11,
  max_window: 501, max_step: 100, min_ref_cells: 10, high_ratio: 2,
};
const RUNNABLE = {
  ok: true, reason: null, genome: "human" as const, assembly: "GRCh38", genome_why: "", source: "log-normalised .raw",
  n_placed: 12000, match: { n_genes: 14000, by_id: 0, by_symbol: 12000, unplaced: 2000, excluded: 0 },
};
const EMPTY: CnvSummary = {
  available: false, runnable: RUNNABLE, defaults: DEFAULTS, running: false, n_cells_total: 300,
  estimate: { need_bytes: 300 << 20, available_bytes: 8 << 30, level: "fits", seconds: 40 },
};
const SAVED: CnvSummary = {
  ...EMPTY,
  available: true,
  run_id: "r1",
  assembly: "GRCh38",
  reference_column: "cell_type",
  reference_groups: ["T cell", "B cell"],
  n_reference_cells: 200,
  n_cells: 300,
  n_genes: 9000,
  n_windows: 800,
  params: { window: 100, step: 10, exclude: ["chrY", "chrMT"], min_frac: 0.01, threshold: 1.5 },
  by_group: {
    column: "cell_type",
    groups: [
      { group: "T cell", n: 100, mean: 0.01, q1: 0.005, median: 0.01, q3: 0.015, lo: 0, hi: 0.02, reference: true, ratio: 1 },
      { group: "Epithelial", n: 100, mean: 0.06, q1: 0.05, median: 0.06, q3: 0.07, lo: 0.03, hi: 0.09, reference: false, ratio: 6 },
    ],
  },
  clusters: [
    { cluster: "2", n: 90, mean: 0.06, ratio: 6, reference_share: 0, gains: ["chr7"], losses: ["chr10"], status: "called", rule: "ratio" },
    { cluster: "0", n: 210, mean: 0.01, ratio: 1, reference_share: 0.95, gains: [], losses: [], status: "none", rule: null },
  ],
  method: "Copy number inferred from expression...",
};
const HEAT: CnvHeatmap = {
  column: "cell_type",
  groups: [
    { group: "T cell", n_sampled: 2, n_total: 100, reference: true },
    { group: "Epithelial", n_sampled: 1, n_total: 100, reference: false },
  ],
  n_rows: 3, n_cols: 2, chromosomes: [{ chromosome: "chr1", start: 0, end: 1 }, { chromosome: "chr2", start: 1, end: 2 }],
  vmax: 0.3, scale: 0.3 / 127, values: btoa(String.fromCharCode(0, 0, 1, 255, 127, 129)), clusters: ["0", "0", "2"],
  n_cells_total: 300,
};

function setDataset() {
  useDatasetStore.setState({
    currentDatasetId: "d1",
    currentDataset: {
      id: "d1", name: "d1", filename: "", n_cells: 300, n_genes: 14000, status: "ready", available_embeddings: [],
      created_at: "",
      obs_columns: [
        { name: "cell_type", dtype: "category", n_unique: 3, values: ["T cell", "B cell", "Epithelial"] },
        { name: "sample", dtype: "category", n_unique: 2, values: ["s1", "s2"] },
      ],
    } as DatasetInfo,
  });
}

describe("CnvSubtab", () => {
  beforeEach(() => {
    Object.values(api).forEach((f) => f.mockReset());
    api.getCnvHeatmap.mockResolvedValue(HEAT);
    useCnvRunStore.getState().reset();
    useCnvRunStore.setState({ version: 0 });
    setDataset();
  });

  it("suggests the normal groups, runs with them and shows progress, then the result", async () => {
    api.getCnv.mockResolvedValue(EMPTY);
    let finish: (s: CnvSummary) => void = () => {};
    api.runCnv.mockImplementation((_id, _body, h) => {
      h.onStart?.({ n_cells: 300, n_genes: 9000, n_windows: 800, genome: "human", assembly: "GRCh38",
        reference_column: "cell_type", reference_groups: ["T cell", "B cell"], n_reference_cells: 200,
        source: "log-normalised .raw", n_low: 10, notes: [], estimate_seconds: 40 });
      h.onProgress?.({ stage: "windows", done: 100, total: 300, elapsed_s: 6 });
      return new Promise((resolve) => { finish = resolve; });
    });
    render(<CnvSubtab />);
    await waitFor(() => screen.getByText("Infer copy number"));
    expect(screen.getByText(/About 40 s and 300 MB of memory/)).toBeTruthy();
    // The cell-type column and its immune groups are suggested; the tumour is left out.
    // The suggestion lands after the first render (an effect): wait for it, CI is slower.
    await waitFor(() => expect((screen.getByLabelText("T cell") as HTMLInputElement).checked).toBe(true));
    expect((screen.getByLabelText("Reference column") as HTMLSelectElement).value).toBe("cell_type");
    expect((screen.getByLabelText("Epithelial") as HTMLInputElement).checked).toBe(false);
    fireEvent.click(screen.getByLabelText("leave out X"));
    fireEvent.click(screen.getByText("Infer copy number"));
    expect(api.runCnv.mock.calls[0]![1]).toEqual({
      reference_column: "cell_type", reference_groups: ["T cell", "B cell"], window: 100, step: 10,
      exclude_chromosomes: ["chrY", "chrMT", "chrX"],
    });
    await waitFor(() => expect(screen.getByTestId("cnv-progress").textContent).toMatch(/100 of 300 cells smoothed/));
    expect(screen.getByText("Cancel")).toBeTruthy();
    api.getCnv.mockResolvedValue(SAVED);
    finish(SAVED);
    await waitFor(() => screen.getByTestId("cnv-heatmap"));
    expect(screen.getByText("Run again")).toBeTruthy();
    expect(refresh).toHaveBeenCalledWith("d1", "cnv_score"); // the new columns reach the pickers
  });

  it("draws the heatmap, the score boxes and the cluster table, and colours the cells", async () => {
    api.getCnv.mockResolvedValue(SAVED);
    render(<CnvSubtab />);
    await waitFor(() => screen.getByTestId("cnv-heatmap"));
    const plots = screen.getAllByTestId("plot").map((p) => p.textContent);
    expect(plots).toContain("heatmap:3x2");
    expect(plots).toContain("box:T cell;box:Epithelial");
    expect(screen.getByText("chr7 gain; chr10 loss")).toBeTruthy();
    expect(screen.getByText(/1 cluster with a high score/)).toBeTruthy();
    expect(screen.queryByText("CNV call")).toBeNull(); // a result saved before the call: no call column
    expect(screen.getByText(/relative to T cell, B cell/)).toBeTruthy();
    fireEvent.click(screen.getByText("CNV cluster"));
    expect(useSettingsStore.getState().colorBy).toBe("cnv_leiden");
    fireEvent.change(screen.getByLabelText("Group the rows by"), { target: { value: "sample" } });
    await waitFor(() => expect(api.getCnvHeatmap).toHaveBeenLastCalledWith("d1", "sample"));
    expect(api.getCnv).toHaveBeenLastCalledWith("d1", "sample");
  });

  it("shows the per-dataset CNV-high call: a cluster under 2x called, the call column to colour by", async () => {
    api.getCnv.mockResolvedValue({
      ...SAVED,
      clusters: [
        SAVED.clusters![0]!,
        { cluster: "3", n: 40, mean: 0.017, ratio: 1.7, reference_share: 0.01, gains: ["chr8"], losses: [], status: "called", rule: "floor" },
        { cluster: "4", n: 30, mean: 0.014, ratio: 1.4, reference_share: 0.02, gains: [], losses: [], status: "none", rule: null },
        SAVED.clusters![1]!,
      ],
      call: { version: 1, floor: 1.33, min_floor: 1.2, high_ratio: 2, clusters: ["2", "3"], n_cells: 130 },
    });
    render(<CnvSubtab />);
    await waitFor(() => screen.getByTestId("cnv-call-note"));
    expect(screen.getByText(/2 clusters called CNV-high \(130 cells\): likely malignant cells/)).toBeTruthy();
    expect(screen.getAllByText("CNV-high")).toHaveLength(2);
    expect(screen.getAllByText("CNV-high").map((b) => b.getAttribute("title"))).toEqual([
      "At least 2x the reference", "Above the reference's own clusters (1.33x) with a chromosome change, under 2x"]);
    expect(screen.getByTestId("cnv-call-note").textContent).toMatch(/not a diagnosis/);
    fireEvent.click(screen.getByText("CNV call"));
    expect(useSettingsStore.getState().colorBy).toBe("cnv_call");
    const t = await hoverTip(screen.getByText("CNV clusters"));
    expect(t).toMatch(/above every cluster made mostly of reference cells \(1.33x here\)/);
  });

  it("says when a call saved by an earlier version no longer applies", async () => {
    api.getCnv.mockResolvedValue({
      ...SAVED,
      clusters: [{ ...SAVED.clusters![0]!, status: "candidate" }],
      call: { version: 1, floor: 1.33, min_floor: 1.2, high_ratio: 2, clusters: ["2"], n_cells: 1234 },
      tumour: { tumour: false, said: null, why: "the dataset's metadata names no tumour" },
      earlier_call: { clusters: ["2"], n_cells: 1234 },
    } satisfies CnvSummary);
    render(<CnvSubtab />);
    await waitFor(() => screen.getByTestId("cnv-earlier-call"));
    expect(screen.getByTestId("cnv-earlier-call").textContent).toMatch(
      /An earlier version called 1,234 cells CNV-high here without tumour context; that call no longer applies/);
    expect(screen.queryByText("CNV call")).toBeNull();
    expect(await hoverTip(screen.getByText("CNV clusters"))).toMatch(/A cluster that passes is a candidate here/);
  });

  it("calls nothing without tumour context and lets the user say the cells come from a tumour", async () => {
    // QA round 11 (v0.94): a liver with no cancer had 25,386 cells called CNV-high.
    const notCalled: CnvSummary = {
      ...SAVED,
      clusters: [
        { ...SAVED.clusters![0]!, status: "candidate" },
        SAVED.clusters![1]!,
      ],
      call: { version: 1, floor: 1.33, min_floor: 1.2, high_ratio: 2, clusters: [], n_cells: 0, tumour: false,
        said: null, why: "the dataset's metadata names no tumour", candidates: ["2"], n_candidate_cells: 90 },
      tumour: { tumour: false, said: null, why: "the dataset's metadata names no tumour" },
    };
    api.getCnv.mockResolvedValue(notCalled);
    render(<CnvSubtab />);
    await waitFor(() => screen.getByTestId("cnv-tumour-context"));
    expect(screen.getByTestId("cnv-tumour-context").textContent).toMatch(
      /No CNV-high call: the dataset's metadata names no tumour\. No cell is marked CNV-high/);
    // QA round 12: a cluster at 2.2x read "high" beside "not called". One word per cluster: candidate
    expect(screen.getByText(/1 candidate cluster \(90 cells\) passes the CNV-high rule; none is called without a tumour/)).toBeTruthy();
    expect(screen.getByText("candidate").getAttribute("title")).toBe(
      "A candidate, not a call: nothing is called without a tumour. At least 2x the reference");
    expect(screen.queryByText("not called")).toBeNull();
    expect(screen.queryByText("high")).toBeNull();
    expect(screen.queryByText("CNV-high")).toBeNull();
    expect(screen.queryByText("CNV call")).toBeNull(); // no call column to colour by
    expect(screen.queryByText(/Follow the dataset/)).toBeNull();
    expect(await hoverTip(screen.getByText("No CNV-high call"))).toMatch(/only on tumour cells/);

    const said: CnvSummary = {
      ...notCalled,
      clusters: [{ ...notCalled.clusters![0]!, status: "called" }, notCalled.clusters![1]!],
      call: { ...notCalled.call!, clusters: ["2"], n_cells: 90, tumour: true, said: true,
        why: "you said these cells come from a tumour" },
      tumour: { tumour: true, said: true, why: "you said these cells come from a tumour" },
    };
    api.setCnvTumour.mockResolvedValue(said);
    api.getCnv.mockResolvedValue(said);
    fireEvent.click(screen.getByText("These cells come from a tumour: call them"));
    expect(api.setCnvTumour).toHaveBeenCalledWith("d1", true);
    await waitFor(() => screen.getByTestId("cnv-call-note"));
    expect(screen.getByTestId("cnv-tumour-context").textContent).toMatch(
      /CNV-high clusters are called because you said these cells come from a tumour/);
    expect(screen.getByText("CNV call")).toBeTruthy();
    expect(refresh).toHaveBeenCalledWith("d1", "cnv_score"); // cnv_call came or went
    api.setCnvTumour.mockResolvedValue(notCalled);
    fireEvent.click(screen.getByText("Follow the dataset's metadata instead"));
    expect(api.setCnvTumour).toHaveBeenLastCalledWith("d1", null);
  });

  it("explains the form and the result on hover, with no info icons", async () => {
    api.getCnv.mockResolvedValue(SAVED);
    render(<CnvSubtab />);
    await waitFor(() => screen.getByTestId("cnv-heatmap"));
    expect(screen.queryByRole("button", { name: /^About/ })).toBeNull();
    const tip = async (text: string | RegExp) => {
      const el = screen.getByText(text);
      const t = await hoverTip(el);
      unhover(el);
      return t;
    };
    expect(await tip("Copy number (inferred from expression)")).toMatch(/It is inferred from RNA, not measured on DNA/);
    expect(await tip(/^Tumour cells often gain or lose/)).toMatch(/inferCNV-style \(Tirosh et al\. 2016/);
    expect(await tip("window")).toMatch(/neighbouring genes on a chromosome are averaged/);
    expect(await tip("CNV clusters")).toMatch(/Cells clustered on their copy-number profiles/);
    // The controls keep their labels.
    expect((screen.getByLabelText("Reference column") as HTMLSelectElement).value).toBe("cell_type");
    expect(screen.getByLabelText("Window (genes)")).toBeTruthy();
  });

  it("says why a dataset cannot run and blocks an all-reference choice", async () => {
    api.getCnv.mockResolvedValueOnce({
      ...EMPTY, runnable: { ...RUNNABLE, ok: false, reason: "The species of this dataset's genes is unclear" },
    });
    const { unmount } = render(<CnvSubtab />);
    await waitFor(() => expect(screen.getByRole("alert").textContent).toMatch(/can't be inferred on this dataset: The species/));
    unmount();
    api.getCnv.mockResolvedValue(EMPTY);
    render(<CnvSubtab />);
    await waitFor(() => screen.getByText("Infer copy number"));
    fireEvent.click(screen.getByLabelText("Epithelial"));
    expect(screen.getByText(/cannot all be the reference/)).toBeTruthy();
    expect((screen.getByText("Infer copy number").closest("button") as HTMLButtonElement).disabled).toBe(true);
  });
});
