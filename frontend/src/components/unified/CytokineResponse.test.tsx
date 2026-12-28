import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor, within } from "@testing-library/react";
import type { CytokineResult } from "@/api/cytokines";
import type { DatasetInfo } from "@/api/types";
import { comparisonText, cytokineHeatmap } from "@/lib/cytokines";
import { GENES_HELP } from "@/lib/help/genes";
import { hoverTip } from "@/test/hoverTip";

const { getCytokineActivity, getActivitySummary } = vi.hoisted(() => ({
  getCytokineActivity: vi.fn(),
  getActivitySummary: vi.fn(),
}));
vi.mock("@/api/cytokines", async (orig) => ({
  ...(await orig<typeof import("@/api/cytokines")>()),
  getCytokineActivity,
}));
vi.mock("@/api/activity", async (orig) => ({
  ...(await orig<typeof import("@/api/activity")>()),
  getActivitySummary,
}));
vi.mock("@/components/plots/Plot", () => ({
  default: ({
    data,
    layout,
  }: {
    data: { type: string; y?: string[]; zmin?: number; zmax?: number }[];
    layout: { xaxis?: { side?: string } };
  }) => (
    <div data-testid="plot" data-xaxis-side={layout.xaxis?.side}>
      {data.map((t) => `${t.type}:${(t.y ?? []).join(",")}:${t.zmin}..${t.zmax}`).join(";")}
    </div>
  ),
}));

import { CytokineResponse } from "./CytokineResponse";
import { UnifiedActivitySubtab } from "./UnifiedActivitySubtab";
import { useDatasetStore } from "@/stores/datasetStore";

const RESULT: CytokineResult = {
  mode: "conditions",
  groupby: "cell_type",
  reference: "rest",
  condition: "stim",
  a: "STIM",
  b: "CTRL",
  cytokines: ["IFN1", "IFNG", "TNFA"],
  groups: ["CD14 Mono", "B"],
  group_cells: [
    [300, 310],
    [200, 190],
  ],
  skipped: [{ group: "pDC", reason: "4 vs 3 cells (need 10 each)" }],
  n_shared_genes: 4669,
  n_signature_genes: 4800,
  z: [
    [41.9, 25.5, -1],
    [48.6, 26.2, 0.5],
  ],
  p: [
    [0.001, 0.001, 0.3],
    [0.001, 0.001, 0.6],
  ],
  coef: [
    [0.1, 0.05, 0],
    [0.1, 0.05, 0],
  ],
  top: [
    { group: "CD14 Mono", cytokines: [{ cytokine: "IFN1", z: 41.9, p: 0.001 }, { cytokine: "IFNG", z: 25.5, p: 0.001 }, { cytokine: "TNFA", z: -1, p: 0.3 }] },
    { group: "B", cytokines: [{ cytokine: "IFN1", z: 48.6, p: 0.001 }, { cytokine: "TNFA", z: 0.5, p: 0.6 }] },
  ],
  lambda: 10000,
  n_permutations: 1000,
  species: "human",
  mapped_by: "human gene symbols",
  matrix_source: "log-normalised X",
  citation: "Jiang et al. 2021",
  source_url: "https://example.org/signature.centroid",
  licence: "GPL-3.0 (data file, fetched at runtime, not redistributed)",
  elapsed_seconds: 0.3,
  reused: false,
};

describe("cytokine helpers", () => {
  it("orders rows by the strongest |z| and keeps the range symmetric", () => {
    const h = cytokineHeatmap(RESULT)!;
    expect(h.y).toEqual(["TNFA", "IFNG", "IFN1"]); // strongest drawn on top (last)
    expect(h.zmax).toBe(48.6);
    expect(h.z[2]).toEqual([41.9, 48.6]);
    expect(comparisonText(RESULT)).toBe("STIM (test) vs CTRL (baseline) within each cell_type group");
    expect(comparisonText({ ...RESULT, mode: "groups", reference: "all", groupby: "leiden" })).toBe(
      "each leiden group vs all cells",
    );
  });
});

describe("CytokineResponse", () => {
  beforeEach(() => {
    getCytokineActivity.mockReset().mockResolvedValue(RESULT);
    getActivitySummary.mockReset().mockResolvedValue(null);
    useDatasetStore.setState({
      currentDatasetId: "d1",
      currentDataset: {
        id: "d1", name: "d1", filename: "", n_cells: 1000, n_genes: 900, status: "ready", available_embeddings: [],
        created_at: "",
        obs_columns: [
          { name: "stim", dtype: "category", n_unique: 2, values: ["CTRL", "STIM"] },
          { name: "cell_type", dtype: "category", n_unique: 3, values: ["B", "CD14 Mono", "pDC"] },
        ],
      } as DatasetInfo,
    });
  });

  it("scores STIM vs CTRL within cell types and shows the heatmap, top list and caption", async () => {
    render(<CytokineResponse groupByColumn="cell_type" setGroupByColumn={() => {}} />);
    fireEvent.click(screen.getByLabelText("Two conditions"));
    fireEvent.change(screen.getByLabelText("Condition column"), { target: { value: "stim" } });
    expect((screen.getByLabelText("Test condition (A)") as HTMLSelectElement).value).toBe("STIM");
    expect((screen.getByLabelText("vs baseline (B)") as HTMLSelectElement).value).toBe("CTRL");
    fireEvent.click(screen.getByRole("button", { name: "Score cytokine response" }));
    await waitFor(() => screen.getByTestId("plot"));
    expect(getCytokineActivity).toHaveBeenCalledWith("d1", {
      mode: "conditions", groupby: "cell_type", condition: "stim", a: "STIM", b: "CTRL",
    });
    expect(screen.getByTestId("plot").textContent).toBe("heatmap:TNFA,IFNG,IFN1:-48.6..48.6");
    expect(screen.getByTestId("plot").getAttribute("data-xaxis-side")).toBe("bottom");
    expect(screen.getByTestId("cytokine-top").textContent).toContain("IFN1 (z 41.9), IFNG (z 25.5)");
    expect(screen.getByTestId("cytokine-top").textContent).toContain("IFN1 (z 48.6)");
    const caption = screen.getByTestId("cytokine-caption").textContent ?? "";
    expect(caption).toContain("STIM (test) vs CTRL (baseline) within each cell_type group");
    expect(caption).toContain("n = 2 groups; 4,669 of 4,800 signature genes.");
    expect(screen.getByText(/Left out: pDC/)).toBeTruthy();
  });

  it("keeps 'Compared with' naming its select, and hovering it shows the catalog tip", async () => {
    render(<CytokineResponse groupByColumn="cell_type" setGroupByColumn={() => {}} />);
    expect((screen.getByLabelText("Compared with") as HTMLSelectElement).value).toBe("rest");
    expect(await hoverTip(screen.getByText("Compared with"))).toBe(GENES_HELP["cytokine.reference"]);
  });

  it("labels a tall heatmap's columns on top, where they are in view", async () => {
    // Capture 2026-10-26: with 40+ cytokines the column labels sat below the fold.
    const cytokines = Array.from({ length: 24 }, (_, i) => `CK${i}`);
    getCytokineActivity.mockResolvedValue({
      ...RESULT,
      cytokines,
      z: [cytokines.map((_, i) => i), cytokines.map((_, i) => -i)],
      p: [cytokines.map(() => 0.01), cytokines.map(() => 0.01)],
      coef: [cytokines.map(() => 0.1), cytokines.map(() => 0.1)],
      top: [],
    });
    render(<CytokineResponse groupByColumn="cell_type" setGroupByColumn={() => {}} />);
    fireEvent.click(screen.getByRole("button", { name: "Score cytokine response" }));
    await waitFor(() => screen.getByTestId("plot"));
    expect(screen.getByTestId("plot").getAttribute("data-xaxis-side")).toBe("top");
  });

  it("needs a group column before scoring groups, and shows a server refusal", async () => {
    render(<CytokineResponse groupByColumn="" setGroupByColumn={() => {}} />);
    const run = screen.getByRole("button", { name: "Score cytokine response" }) as HTMLButtonElement;
    expect(run.disabled).toBe(true);
    getCytokineActivity.mockRejectedValueOnce(new Error("Only 120 of the 4800 CytoSig genes matched"));
    const { unmount } = render(<CytokineResponse groupByColumn="stim" setGroupByColumn={() => {}} />);
    fireEvent.click(screen.getAllByRole("button", { name: "Score cytokine response" })[1]!);
    await waitFor(() => expect(screen.getByRole("alert").textContent).toMatch(/Only 120/));
    expect(getCytokineActivity).toHaveBeenCalledWith("d1", { mode: "groups", groupby: "stim", reference: "rest" });
    unmount();
  });

  it("names the ortholog mapping on a mouse dataset, or the upper-case fallback", async () => {
    getCytokineActivity.mockResolvedValueOnce({
      ...RESULT, species: "mouse",
      mapped_by: "human signature genes mapped to mouse through HCOP orthologs (pairs backed by 3+ resources)",
    });
    const { unmount } = render(<CytokineResponse groupByColumn="stim" setGroupByColumn={() => {}} />);
    fireEvent.click(screen.getByRole("button", { name: "Score cytokine response" }));
    await waitFor(() => screen.getByText(/through HCOP orthologs \(4,800 signature genes found\)/));
    unmount();
    getCytokineActivity.mockResolvedValueOnce({
      ...RESULT, species: "mouse",
      mapped_by: "mouse symbols upper-cased to human; HCOP orthologs unavailable: offline",
    });
    render(<CytokineResponse groupByColumn="stim" setGroupByColumn={() => {}} />);
    fireEvent.click(screen.getByRole("button", { name: "Score cytokine response" }));
    await waitFor(() => screen.getByText(/matched by gene symbol in upper case/));
  });

  it("says which cytokines hold across donors, sends the donor column, and warns without a test", async () => {
    const top = [{ group: "CD14 Mono", cytokines: [
      { cytokine: "IFN1", z: 41.9, p: 0.001, donor_fdr: 5.2e-8, across: "holds" as const, agree: 8 },
      { cytokine: "IFNG", z: 25.5, p: 0.001, donor_fdr: 0.31, across: "not shown" as const, agree: 5 },
    ] }];
    const donors = { key: "Donor", tested: true, groups: [], t: [], p: [], fdr: [], difference: [], agree: [], alpha: 0.05 };
    getCytokineActivity.mockResolvedValue({ ...RESULT, top, donors, donor_note: "Tested across 'Donor' values." });
    const { unmount } = render(<CytokineResponse groupByColumn="cell_type" setGroupByColumn={() => {}} />);
    fireEvent.click(screen.getByLabelText("Two conditions"));
    fireEvent.change(screen.getByLabelText("Condition column"), { target: { value: "stim" } });
    fireEvent.click(screen.getByRole("button", { name: "Score cytokine response" }));
    const list = await screen.findByTestId("cytokine-top");
    expect(list.textContent).toContain("IFN1 (z 41.9, FDR 5e-8 across Donor), IFNG (z 25.5, not shown across Donor: FDR 0.310)");
    expect(screen.getByTestId("cytokine-donors").className).not.toContain("amber");
    expect(getCytokineActivity.mock.calls[0]![1]).not.toHaveProperty("sample_key");
    unmount();

    getCytokineActivity.mockResolvedValue({ ...RESULT, donor_note: "No donor or sample column with replicates was found" });
    render(<CytokineResponse groupByColumn="cell_type" setGroupByColumn={() => {}} />);
    fireEvent.click(screen.getByLabelText("Two conditions"));
    fireEvent.change(screen.getByLabelText("Condition column"), { target: { value: "stim" } });
    fireEvent.click(screen.getByRole("button", { name: "Score cytokine response" }));
    expect((await screen.findByTestId("cytokine-donors")).className).toContain("amber");
  });

  it("offers a 3-donor column, and drops the choice once it is the condition", async () => {
    const ds = useDatasetStore.getState().currentDataset!;
    useDatasetStore.setState({ currentDataset: { ...ds, obs_columns: [
      ...ds.obs_columns, { name: "mouse", dtype: "category", n_unique: 3, values: ["m1", "m2", "m3"] },
      { name: "n_genes", dtype: "int32", n_unique: 900 }] } });
    render(<CytokineResponse groupByColumn="cell_type" setGroupByColumn={() => {}} />);
    const go = () => fireEvent.click(screen.getByRole("button", { name: "Score cytokine response" }));
    fireEvent.click(screen.getByLabelText("Two conditions"));
    fireEvent.change(screen.getByLabelText("Condition column"), { target: { value: "stim" } });
    expect(within(screen.getByLabelText("Donors or samples")).queryByText(/n_genes/)).toBeNull();
    fireEvent.change(screen.getByLabelText("Donors or samples"), { target: { value: "mouse" } });
    go();
    await waitFor(() => expect(getCytokineActivity).toHaveBeenCalledTimes(1));
    expect(getCytokineActivity.mock.calls[0]![1]).toMatchObject({ sample_key: "mouse" });
    await screen.findByTestId("cytokine-top");
    fireEvent.change(screen.getByLabelText("Condition column"), { target: { value: "mouse" } });
    go();
    await waitFor(() => expect(getCytokineActivity).toHaveBeenCalledTimes(2));
    expect(getCytokineActivity.mock.calls[1]![1]).not.toHaveProperty("sample_key");
  });

  it("opens from the activity subtab", async () => {
    render(<UnifiedActivitySubtab onScore={vi.fn()} groupByColumn="" setGroupByColumn={() => {}} />);
    fireEvent.click(screen.getByRole("button", { name: "Cytokine response" }));
    expect(screen.getByRole("button", { name: "Score cytokine response" })).toBeTruthy();
    expect(await hoverTip(screen.getByText("Cytokine response (CytoSig)"))).toContain("CytoSig (Jiang et al. 2021)");
  });
});
