import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { DatasetInfo } from "@/api/types";

const { apiFetch, annotationMounts } = vi.hoisted(() => ({ apiFetch: vi.fn(), annotationMounts: { n: 0 } }));
vi.mock("@/api/client", async () => ({ ...(await vi.importActual<object>("@/api/client")), apiFetch }));
// The cards beside the stepper fetch on their own; not what is tested here.
vi.mock("@/components/panels/QcPlots", () => ({ QcPlots: () => null }));
vi.mock("@/components/panels/ClusterQcTable", () => ({ ClusterQcTable: () => null }));
vi.mock("@/components/panels/QcReportCard", () => ({ QcReportCard: () => null }));
vi.mock("@/components/panels/AnnotationControl", async () => {
  const { useEffect } = await vi.importActual<typeof import("react")>("react");
  return {
    AnnotationControl: () => {
      useEffect(() => void (annotationMounts.n += 1), []);
      return null;
    },
  };
});
vi.mock("@/components/panels/AnnotationConfidenceCard", () => ({ AnnotationConfidenceCard: () => null }));
vi.mock("@/components/panels/MeanVariancePlot", () => ({ MeanVariancePlot: () => null }));
vi.mock("@/components/qc/SequencingQc", () => ({ SequencingQc: () => null }));
vi.mock("@/components/qc/Hashing", () => ({ Hashing: () => null }));

import { DataAssessmentPanel } from "./DataAssessmentPanel";
import { useDatasetStore } from "@/stores/datasetStore";

const STEPS = [
  "qc_metrics", "doublet_detection", "filtering", "normalization", "log_transform",
  "highly_variable_genes", "scaling", "pca", "batch_correction", "neighbors", "clustering",
  "embeddings", "marker_genes", "enrichment", "cell_cycle", "dissociation_stress",
];
const MISSING = new Set(["qc_metrics", "doublet_detection"]);

const DATASET = {
  id: "d1", name: "d1", filename: "d1.h5ad", n_cells: 10, n_genes: 5, status: "ready",
  available_embeddings: [], obs_columns: [], created_at: "",
} as unknown as DatasetInfo;

function assessment() {
  return {
    ...Object.fromEntries(
      STEPS.map((s) => [s, { done: !MISSING.has(s), confidence: "high", details: "" }]),
    ),
    normalization_method: null,
    qc_threshold_mode: null,
  };
}

/** A run-stream response the test writes events into, and closes. */
function controlledStream() {
  let ctrl!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({ start: (c) => void (ctrl = c) });
  const enc = new TextEncoder();
  return {
    response: new Response(body, { status: 200 }),
    send: (event: string, data: unknown) => ctrl.enqueue(enc.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)),
    raw: (text: string) => ctrl.enqueue(enc.encode(text)),
    close: () => ctrl.close(),
  };
}

function renderPanel() {
  return render(
    <QueryClientProvider client={new QueryClient()}>
      <DataAssessmentPanel />
    </QueryClientProvider>,
  );
}

const RESULT = { steps_skipped: [], errors: {}, elapsed_seconds: 1, output_path: null, unknown_steps: [] };

describe("DataAssessmentPanel run progress: watchdog, Cancel, outcome", () => {
  const fetchSpy = vi.fn();
  let stream: ReturnType<typeof controlledStream>;

  beforeEach(() => {
    stream = controlledStream();
    apiFetch.mockReset().mockImplementation(async (path: string) => {
      if (path.endsWith("/assessment")) return assessment();
      if (path.endsWith("/assessment/cancel")) return { cancelling: true, step: "doublet_detection" };
      if (path.includes("/qc/doublets")) return { suggestion: null };
      return DATASET;
    });
    fetchSpy.mockReset().mockImplementation(async () => stream.response);
    vi.stubGlobal("fetch", fetchSpy);
    useDatasetStore.setState({ currentDatasetId: "d1", currentDataset: DATASET });
  });
  afterEach(() => vi.unstubAllGlobals());

  async function startRun() {
    renderPanel();
    const run = await screen.findByRole("button", { name: /Run 2 Steps/ });
    fireEvent.click(run);
    await waitFor(() => expect(fetchSpy).toHaveBeenCalled());
    expect(fetchSpy.mock.calls[0]?.[0]).toMatch(/\/assessment\/run-stream$/);
  }

  it("refreshes the assessment after a run without unmounting the cards (v0.92)", async () => {
    // The annotation card awaits the run, then reads its decided-clusters note: an
    // "Analyzing" swap unmounted it and the note never showed.
    annotationMounts.n = 0;
    await startRun();
    expect(annotationMounts.n).toBe(1);
    stream.send("complete", { ...RESULT, steps_run: ["qc_metrics", "doublet_detection"], status: "complete" });
    stream.close();
    await waitFor(() => expect(apiFetch.mock.calls.filter(([p]) => String(p).endsWith("/assessment")).length).toBe(2));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledWith("/datasets/d1"));
    expect(screen.queryByText("Analyzing dataset...")).toBeNull();
    expect(annotationMounts.n).toBe(1);
  });

  it("shows the watchdog's warnings in words, then a Cancel that ends as 'cancelled'", async () => {
    await startRun();
    stream.send("step_start", { step: "qc_metrics", index: 0, total: 2 });
    stream.send("step_done", { step: "qc_metrics", index: 0, elapsed: 1 });
    stream.send("step_start", { step: "doublet_detection", index: 1, total: 2 });
    stream.send("watchdog", {
      type: "watchdog", kind: "memory", threshold_pct: 90, used_gb: 7.3, limit_gb: 8, pct: 91,
      limited: true, step: "doublet_detection",
    });
    // An event split across two chunks still arrives.
    stream.raw("event: watchdog\n");
    stream.raw('data: {"type":"watchdog","kind":"slow_step","step":"doublet_detection","elapsed_s":185}\n\n');

    expect(await screen.findByText(/Memory at 91% of the 8.0 GB limit\. If it runs out, the system stops the backend; Cancel keeps the dataset as it was\./)).toBeTruthy();
    expect(screen.getByText("Doublet Detection: 3 min so far.")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledWith("/datasets/d1/assessment/cancel", { method: "POST" }));
    expect(await screen.findByText(/Cancelling: Doublet Detection finishes first, then the run stops without saving\./)).toBeTruthy();
    expect(screen.getByRole("button", { name: /Cancelling/ })).toBeDisabled();

    stream.send("complete", {
      ...RESULT, steps_run: ["qc_metrics", "doublet_detection"], status: "cancelled",
      stop_reason: "Cancelled before saving: nothing was saved, so the dataset is as it was before the run.",
      resources: { peak_gb: 7.4, limit_gb: 8, sample_seconds: 2, steps: {}, start_gb: 1, limited: true, write_s: null },
    });
    stream.close();

    expect(await screen.findByText("Run cancelled")).toBeTruthy();
    expect(screen.getByText("Cancelled before saving: nothing was saved, so the dataset is as it was before the run.")).toBeTruthy();
    expect(screen.getByText("Finished before the cancel, not saved: QC Metrics, Doublet Detection.")).toBeTruthy();
    expect(screen.getByText("Peak memory 7.4 of 8.0 GB (sampled every 2 s).")).toBeTruthy();
    expect(screen.getByText(/Cancelled: 2 of 2 steps finished/)).toBeTruthy();
    expect(screen.queryByText(/Pipeline completed/)).toBeNull();
    expect(screen.queryByRole("button", { name: "Cancel" })).toBeNull();
  });

  it("says a run stopped before a step, and that the steps done were not saved", async () => {
    await startRun();
    stream.send("step_start", { step: "qc_metrics", index: 0, total: 2 });
    stream.send("step_done", { step: "qc_metrics", index: 0, elapsed: 1 });
    stream.send("complete", {
      ...RESULT, steps_run: ["qc_metrics"], status: "stopped",
      stop_reason: "Doublet detection needs about 5 GB and 2 GB is free.",
    });
    stream.close();
    expect(await screen.findByText("Run stopped")).toBeTruthy();
    expect(screen.getByText("Doublet detection needs about 5 GB and 2 GB is free.")).toBeTruthy();
    expect(screen.getByText("Finished before the stop, not saved: QC Metrics.")).toBeTruthy();
  });

  it("keeps a completed run's result after the assessment refreshes, with its peak memory", async () => {
    await startRun();
    stream.send("complete", {
      ...RESULT, steps_run: ["qc_metrics", "doublet_detection"], status: "complete",
      resources: { peak_gb: 2.5, limit_gb: 8, sample_seconds: 2, steps: {}, start_gb: 1, limited: true, write_s: 1 },
    });
    stream.close();
    expect(await screen.findByText(/Pipeline completed in 1s/)).toBeTruthy();
    await waitFor(() => expect(apiFetch.mock.calls.filter(([p]) => String(p).endsWith("/assessment")).length).toBe(2));
    expect(screen.getByText(/Pipeline completed in 1s/)).toBeTruthy();
    expect(screen.getByText("Peak memory 2.5 of 8.0 GB (sampled every 2 s).")).toBeTruthy();
  });

  it("a run that finished with errors: not 'complete'; what failed, what was skipped, what was removed", async () => {
    await startRun();
    stream.send("step_start", { step: "qc_metrics", index: 0, total: 2 });
    stream.send("step_error", { step: "qc_metrics", index: 0, error: "out of disk" });
    stream.send("step_skipped", {
      step: "doublet_detection", index: 1, total: 2, because: "qc_metrics",
      reason: "Skipped: it needs qc metrics, which failed.",
    });
    stream.send("complete", {
      ...RESULT, steps_run: [], status: "finished_with_errors", errors: { qc_metrics: "out of disk" },
      steps_skipped: ["doublet_detection"], skipped: { doublet_detection: "qc_metrics" },
      cleared: { obsm: ["X_pca", "X_umap"], uns: ["scview_active_clustering"] },
    });
    stream.close();
    const card = await screen.findByTestId("run-with-errors");
    expect(card).toHaveTextContent("Pipeline finished with errors in 1s");
    expect(card).toHaveTextContent("QC Metrics failed: out of disk");
    expect(card).toHaveTextContent("Skipped, as they need a step that failed: Doublet Detection (needs QC Metrics).");
    expect(card).toHaveTextContent(
      "Results of an earlier run that these steps would have replaced were removed, as they no longer match the data: PCA, UMAP and active clustering.",
    );
    expect(screen.getByText(/Finished with errors: 0 of 2 steps ran/)).toBeTruthy();
    expect(screen.queryByText(/Pipeline completed/)).toBeNull();
    expect(screen.queryByText(/All 2 steps complete/)).toBeNull();
    expect(screen.getByTitle("QC Metrics: failed")).toHaveTextContent("✗ QC Metrics");
    expect(screen.getByTitle("Doublet Detection: skipped (needs a step that failed)")).toBeTruthy();
  });

  it("keeps the step count after the last step: step_done carries no total", async () => {
    await startRun();
    stream.send("step_start", { step: "qc_metrics", index: 0, total: 2 });
    stream.send("step_done", { step: "qc_metrics", index: 0, elapsed: 1 });
    stream.send("step_start", { step: "doublet_detection", index: 1, total: 2 });
    stream.send("step_done", { step: "doublet_detection", index: 1, elapsed: 1 });
    stream.send("complete", { ...RESULT, steps_run: ["qc_metrics", "doublet_detection"], status: "complete" });
    stream.close();
    expect(await screen.findByText("All 2 steps complete")).toBeTruthy();
  });

  const REFUSAL =
    "In memory the run needs about 8.2 GB more at its peak, more than scView can give it with its working " +
    "reserve, so it runs in large-dataset mode: the matrices stay on disk, read in blocks. Large-dataset mode " +
    "converts the dataset for good: X stays log-normalised. Nothing was run: run it again allowing " +
    "large-dataset mode to convert it, or free memory first.";

  it("asks before a run converts the dataset, and on yes runs it again allowing it", async () => {
    const second = controlledStream();
    fetchSpy.mockImplementationOnce(async () => stream.response).mockImplementationOnce(async () => second.response);
    const confirm = vi.fn<(question: string) => boolean>(() => true);
    vi.stubGlobal("confirm", confirm);
    await startRun();
    const body = (call: number) => JSON.parse(String((fetchSpy.mock.calls[call]?.[1] as RequestInit).body));
    expect(body(0).allow_large_mode).toBe(false);
    stream.send("error", { error: REFUSAL });
    stream.close();
    await waitFor(() => expect(fetchSpy).toHaveBeenCalledTimes(2));
    const question = String(confirm.mock.calls[0]?.[0]);
    expect(question).toContain("converts the dataset for good");
    expect(question).toContain("Run it in large-dataset mode anyway?");
    expect(question).not.toContain("Nothing was run");
    expect(body(1).allow_large_mode).toBe(true);
    second.send("complete", { ...RESULT, steps_run: ["qc_metrics", "doublet_detection"], status: "complete" });
    second.close();
    expect(await screen.findByText(/Pipeline completed in 1s/)).toBeTruthy();
    expect(screen.queryByText(REFUSAL)).toBeNull();
  });

  it("a run refused for the column-stored matrix: the offer, then the same run again", async () => {
    const COLUMN_STORED =
      "In memory the run needs about 2.2 GB more at its peak, so it runs in large-dataset mode. That mode reads " +
      "the matrix in blocks of cells, and this dataset's is stored by columns (X, raw/X). Nothing was run: store " +
      "the dataset by rows first (about 30 s and 1.7 GB of disk; no value changes), then run it again.";
    const rewrite = controlledStream();
    const second = controlledStream();
    const confirm = vi.fn<(question: string) => boolean>(() => true);
    vi.stubGlobal("confirm", confirm);
    fetchSpy.mockImplementation(async (url: string) => {
      if (String(url).endsWith("/storage/by-rows")) return rewrite.response;
      return fetchSpy.mock.calls.filter((c) => String(c[0]).endsWith("/run-stream")).length === 1
        ? stream.response
        : second.response;
    });
    apiFetch.mockImplementation(async (path: string) => {
      if (path.endsWith("/assessment")) return assessment();
      if (path.endsWith("/storage"))
        return { dataset_id: "d1", column_stored: ["X"], blocks_large_mode: ["X"], files: 1, seconds: 32,
                 disk_bytes: 1.7 * 1024 ** 3, disk_free_bytes: 9e11, enough_disk: true, memory_bytes: 1 };
      if (path.includes("/qc/doublets")) return { suggestion: null };
      return DATASET;
    });
    await startRun();
    const body = (call: number) => JSON.parse(String((fetchSpy.mock.calls[call]?.[1] as RequestInit).body));
    stream.send("error", { error: COLUMN_STORED });
    stream.close();
    const offer = await screen.findByRole("button", { name: /Store this dataset by rows \(about 30 s, 1\.7 GB of disk\)/ });
    expect(confirm).not.toHaveBeenCalled(); // not the conversion question: that would not help
    expect(screen.queryByText(COLUMN_STORED)).toBeNull(); // the offer, not the API's sentence
    expect(fetchSpy).toHaveBeenCalledTimes(1); // nothing rewritten without the click
    fireEvent.click(offer);
    await waitFor(() => expect(fetchSpy).toHaveBeenCalledTimes(2));
    expect(String(fetchSpy.mock.calls[1]?.[0])).toMatch(/\/datasets\/d1\/storage\/by-rows$/);
    rewrite.send("progress", { done: 5, total: 10 });
    expect(await screen.findByText(/Storing by rows: 50%/)).toBeTruthy();
    rewrite.send("result", { converted: ["X"], seconds: 30, bytes_before: 1, bytes_after: 2 });
    rewrite.send("complete", {});
    rewrite.close();
    await waitFor(() => expect(fetchSpy).toHaveBeenCalledTimes(3)); // the same run, again
    expect(String(fetchSpy.mock.calls[2]?.[0])).toMatch(/\/assessment\/run-stream$/);
    expect(body(2).steps).toEqual(body(0).steps);
    expect(body(2).allow_large_mode).toBe(false);
    second.send("complete", { ...RESULT, steps_run: ["qc_metrics", "doublet_detection"], status: "complete" });
    second.close();
    expect(await screen.findByText(/Pipeline completed in 1s/)).toBeTruthy();
    expect(screen.queryByTestId("store-by-rows-offer")).toBeNull();
  });

  it("on no, nothing runs and the refusal stays on screen", async () => {
    const confirm = vi.fn<(question: string) => boolean>(() => false);
    vi.stubGlobal("confirm", confirm);
    await startRun();
    stream.send("error", { error: REFUSAL });
    stream.close();
    expect(await screen.findByText(REFUSAL)).toBeTruthy();
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it("shows a refused run's reason through readError, not its JSON", async () => {
    const detail = "Unknown pipeline step 'umap' (did you mean 'embeddings'?). Valid steps: qc_metrics, embeddings.";
    fetchSpy.mockImplementation(async () => new Response(JSON.stringify({ detail }), { status: 422 }));
    renderPanel();
    fireEvent.click(await screen.findByRole("button", { name: /Run 2 Steps/ }));
    expect(await screen.findByText(detail)).toBeTruthy();
    expect(screen.queryByText(/"detail"/)).toBeNull();
  });
});

describe("DataAssessmentPanel: a dataset open from its file and stored by columns", () => {
  const STORAGE = {
    dataset_id: "d1", column_stored: ["X", "raw/X"], blocks_large_mode: ["X", "raw/X"], files: 1, seconds: 32,
    disk_bytes: 1.7 * 1024 ** 3, disk_free_bytes: 9e11, enough_disk: true, memory_bytes: 1,
  };
  beforeEach(() => {
    useDatasetStore.setState({ currentDatasetId: "d1", currentDataset: DATASET });
  });
  afterEach(() => vi.unstubAllGlobals());

  it.each([
    [true, 1],
    [false, 0],
  ])("open_by_columns %s: the rewrite offered %i times, before any run, never started", async (open, n) => {
    const fetchSpy = vi.fn();
    vi.stubGlobal("fetch", fetchSpy);
    apiFetch.mockReset().mockImplementation(async (path: string) => {
      if (path.endsWith("/assessment")) return assessment();
      if (path.endsWith("/storage")) return { ...STORAGE, open_by_columns: open };
      if (path.includes("/qc/doublets")) return { suggestion: null };
      return DATASET;
    });
    renderPanel();
    await waitFor(() => expect(apiFetch.mock.calls.some((c) => String(c[0]).endsWith("/d1/storage"))).toBe(true));
    if (n) {
      const offer = await screen.findByTestId("store-by-rows-offer");
      expect(offer).toHaveTextContent("reading any of its cells there reads the whole matrix");
    } else {
      await new Promise((r) => setTimeout(r, 50));
    }
    expect(screen.queryAllByTestId("store-by-rows-offer")).toHaveLength(n);
    expect(fetchSpy).not.toHaveBeenCalled(); // nothing rewritten without the click
  });
});
