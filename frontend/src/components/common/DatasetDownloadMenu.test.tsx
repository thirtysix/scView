import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

const api = vi.hoisted(() => ({
  getH5adInfo: vi.fn(),
  downloadTable: vi.fn(),
  downloadRecipeFile: vi.fn(),
  downloadUrl: vi.fn(),
  h5adDownloadUrl: (id: string) => `/api/v1/datasets/${id}/export/h5ad`,
}));
vi.mock("@/api/export", () => api);
vi.mock("@/api/rdsExport", () => ({ getRExportInfo: () => new Promise(() => {}) }));

import { DatasetDownloadMenu } from "./DatasetDownloadMenu";

describe("DatasetDownloadMenu", () => {
  beforeEach(() => vi.clearAllMocks());

  it("shows the .h5ad size before downloading it", async () => {
    api.getH5adInfo.mockResolvedValue({
      filename: "scview_pbmc.h5ad",
      size_bytes: 1_200_000_000,
      source: "derived",
      source_label: "processed",
    });
    render(<DatasetDownloadMenu datasetId="abc" />);
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    expect(screen.getByText("Checking size…")).toBeInTheDocument();
    expect(await screen.findByText("Processed · 1.20 GB")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("menuitem", { name: /Dataset \(\.h5ad\)/ }));
    expect(api.downloadUrl).toHaveBeenCalledWith("/api/v1/datasets/abc/export/h5ad", "scview_pbmc.h5ad");
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  });

  it("says when the .h5ad no longer holds the large uns entries scView does not read", async () => {
    api.getH5adInfo.mockResolvedValue({
      filename: "scview_atlas.h5ad",
      size_bytes: 4_300_000_000,
      source: "derived",
      source_label: "processed",
      left_out: { entries: [{ name: "neighbors/rp_forest" }, { name: "antibody_X" }], note: "This file does not hold ..." },
    });
    render(<DatasetDownloadMenu datasetId="abc" />);
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    expect(
      await screen.findByText("Processed · 4.30 GB · without 2 large uns entries scView does not read (History names them)"),
    ).toBeInTheDocument();
  });

  it("keeps the .h5ad item disabled when there is no file", async () => {
    api.getH5adInfo.mockRejectedValue(new Error("404"));
    render(<DatasetDownloadMenu datasetId="abc" compact />);
    fireEvent.click(screen.getByRole("button", { name: "Download" }));
    expect(await screen.findByText("No .h5ad file available yet")).toBeInTheDocument();
    expect(screen.getByRole("menuitem", { name: /Dataset \(\.h5ad\)/ })).toBeDisabled();
  });

  it("offers the replay script and the run manifest", async () => {
    api.getH5adInfo.mockResolvedValue({ filename: "f.h5ad", size_bytes: 10, source: "uploads", source_label: "as uploaded" });
    api.downloadRecipeFile.mockResolvedValue(undefined);
    render(<DatasetDownloadMenu datasetId="abc" />);
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    fireEvent.click(screen.getByRole("menuitem", { name: /Replay script \(\.py\)/ }));
    expect(api.downloadRecipeFile).toHaveBeenCalledWith("abc", "script");
    await waitFor(() => expect(screen.queryByRole("menu")).not.toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    fireEvent.click(screen.getByRole("menuitem", { name: /Run manifest \(\.json\)/ }));
    expect(api.downloadRecipeFile).toHaveBeenLastCalledWith("abc", "manifest");
  });

  it("opens the R export dialog for a Seurat object and for a SingleCellExperiment", async () => {
    api.getH5adInfo.mockResolvedValue({ filename: "f.h5ad", size_bytes: 10, source: "uploads", source_label: "as uploaded" });
    render(<DatasetDownloadMenu datasetId="abc" />);
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    expect(screen.getByText("For R: readRDS(); needs SeuratObject 5 or later")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("menuitem", { name: /Seurat object \(\.rds\)/ }));
    expect(await screen.findByRole("dialog", { name: "Seurat object (.rds)" })).toBeInTheDocument();
    fireEvent.click(screen.getAllByRole("button", { name: "Close" })[0]!);
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    fireEvent.click(screen.getByRole("menuitem", { name: /SingleCellExperiment \(\.rds\)/ }));
    expect(await screen.findByRole("dialog", { name: "SingleCellExperiment (.rds)" })).toBeInTheDocument();
  });

  it("asks for the marker table and shows a failure in the menu", async () => {
    api.getH5adInfo.mockResolvedValue({ filename: "f.h5ad", size_bytes: 10, source: "uploads", source_label: "as uploaded" });
    api.downloadTable.mockRejectedValue(new Error("No marker genes found in this dataset."));
    render(<DatasetDownloadMenu datasetId="abc" />);
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    fireEvent.click(screen.getByRole("menuitem", { name: /Marker genes \(\.xlsx\)/ }));
    expect(api.downloadTable).toHaveBeenCalledWith("abc", "markers", "xlsx");
    expect(await screen.findByRole("alert")).toHaveTextContent("No marker genes found");
    await waitFor(() => expect(screen.getByRole("menu")).toBeInTheDocument());
  });
});
