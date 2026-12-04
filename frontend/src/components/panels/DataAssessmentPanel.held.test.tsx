import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { DatasetInfo } from "@/api/types";

const { apiFetch } = vi.hoisted(() => ({ apiFetch: vi.fn() }));
vi.mock("@/api/client", () => ({ apiFetch }));
vi.mock("@/components/panels/QcPlots", () => ({ QcPlots: () => null }));
vi.mock("@/components/panels/ClusterQcTable", () => ({ ClusterQcTable: () => null }));
vi.mock("@/components/panels/QcReportCard", () => ({ QcReportCard: () => null }));
vi.mock("@/components/panels/AnnotationControl", () => ({ AnnotationControl: () => null }));
vi.mock("@/components/panels/AnnotationConfidenceCard", () => ({ AnnotationConfidenceCard: () => null }));
vi.mock("@/components/panels/MeanVariancePlot", () => ({ MeanVariancePlot: () => null }));
vi.mock("@/components/qc/SequencingQc", () => ({ SequencingQc: () => null }));
vi.mock("@/components/qc/Hashing", () => ({ Hashing: () => null }));

import { DataAssessmentPanel } from "./DataAssessmentPanel";
import { useDatasetStore } from "@/stores/datasetStore";

const DATASET = {
  id: "d1", name: "d1", filename: "d1.h5ad", n_cells: 10, n_genes: 5, status: "ready",
  available_embeddings: [], obs_columns: [], created_at: "",
} as DatasetInfo;

describe("DataAssessmentPanel while a run started elsewhere holds the dataset", () => {
  beforeEach(() => {
    apiFetch.mockReset().mockImplementation((path: string) => {
      if (path.endsWith("/activity")) {
        return Promise.resolve({ dataset_id: "d1", run: { step: "highly_variable_genes", cancelling: false }, edit: false });
      }
      return new Promise(() => {}); // the assessment waits behind the run
    });
    useDatasetStore.setState({ currentDatasetId: "d1", currentDataset: DATASET });
  });

  it("says it waits for the run and names the step, not a bare spinner", async () => {
    render(
      <QueryClientProvider client={new QueryClient()}>
        <DataAssessmentPanel />
      </QueryClientProvider>,
    );
    await waitFor(() => screen.getByText("Waiting for the run to finish (now: Highly variable genes)"));
    expect(screen.queryByText("Analyzing dataset...")).toBeNull();
    expect(screen.getByTestId("dataset-held").textContent).toMatch(
      /A pipeline run is working on this dataset \(now: Highly variable genes\)\. The cards here wait for it/);
  });
});

describe("DataAssessmentPanel while a computation that holds no lock runs", () => {
  beforeEach(() => {
    apiFetch.mockReset().mockImplementation((path: string) => {
      if (path.endsWith("/activity")) {
        return Promise.resolve({
          dataset_id: "d1", run: null, edit: false,
          compute: [{ kind: "cnv", label: "Copy number", started: new Date().toISOString() }],
        });
      }
      return new Promise(() => {}); // still loading, but not behind the computation
    });
    useDatasetStore.setState({ currentDatasetId: "d1", currentDataset: DATASET });
  });

  it("shows no waiting banner: its requests do not wait for copy number", async () => {
    render(
      <QueryClientProvider client={new QueryClient()}>
        <DataAssessmentPanel />
      </QueryClientProvider>,
    );
    await waitFor(() => expect(apiFetch).toHaveBeenCalledWith(expect.stringMatching(/\/activity$/)));
    await waitFor(() => screen.getByText("Analyzing dataset..."));
    await new Promise((r) => setTimeout(r, 20)); // the activity answer has been rendered
    expect(screen.queryByTestId("dataset-held")).toBeNull();
    expect(screen.getByText("Analyzing dataset...")).toBeTruthy();
  });
});
