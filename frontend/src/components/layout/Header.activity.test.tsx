import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { DatasetInfo } from "@/api/types";

const { getDatasetActivity } = vi.hoisted(() => ({ getDatasetActivity: vi.fn() }));
vi.mock("@/api/system", () => ({ getDatasetActivity }));
vi.mock("@/components/common/DatasetDownloadMenu", () => ({ DatasetDownloadMenu: () => null }));
vi.mock("@/components/common/SessionMenu", () => ({ SessionMenu: () => null }));
vi.mock("@/components/common/ShareLinkButton", () => ({ ShareLinkButton: () => null }));

import { Header } from "./Header";
import { useDatasetStore } from "@/stores/datasetStore";

const DATASET = {
  id: "d1", name: "d1", filename: "d1.h5ad", n_cells: 10, n_genes: 5, status: "ready",
  available_embeddings: [], obs_columns: [], created_at: "",
} as DatasetInfo;

function show() {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <Header />
    </QueryClientProvider>,
  );
}

describe("Header status chip", () => {
  beforeEach(() => useDatasetStore.setState({ currentDatasetId: "d1", currentDataset: DATASET }));

  it("says the run and its step while one holds the dataset, not ready", async () => {
    // QA round 10: a large-mode run saved for 3.8 minutes with "ready" in the header.
    getDatasetActivity.mockResolvedValue({ dataset_id: "d1", run: { step: "clustering", cancelling: false }, edit: false });
    show();
    await waitFor(() => expect(screen.getByTestId("dataset-status").textContent).toBe("running: Clustering"));
    expect(screen.getByTestId("dataset-status").getAttribute("title")).toBe(
      "Waiting for the run to finish (now: Clustering)");
    expect(getDatasetActivity).toHaveBeenCalledWith("d1");
  });

  it("says ready when nothing holds it", async () => {
    getDatasetActivity.mockResolvedValue({ dataset_id: "d1", run: null, edit: false });
    show();
    await waitFor(() => expect(getDatasetActivity).toHaveBeenCalled());
    expect(screen.getByTestId("dataset-status").textContent).toBe("ready");
  });

  it("says a long computation that holds no lock (copy number), not ready", async () => {
    // v0.92 live check: /activity said nothing while copy number computed for minutes.
    getDatasetActivity.mockResolvedValue({
      dataset_id: "d1", run: null, edit: false,
      compute: [{ kind: "cnv", label: "Copy number", started: new Date().toISOString() }],
    });
    show();
    await waitFor(() => expect(screen.getByTestId("dataset-status").textContent).toBe("running: Copy number"));
    expect(screen.getByTestId("dataset-status").className).toMatch(/bg-amber-100/);
    expect(screen.getByTestId("dataset-status").getAttribute("title")).toMatch(
      /^Running on this dataset: Copy number \(under a minute\)\./);
  });
});
