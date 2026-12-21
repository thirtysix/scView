import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it, vi } from "vitest";

const client = vi.hoisted(() => ({ apiFetch: vi.fn() }));
vi.mock("./client", () => client);

import { getRunPreflight } from "./preflight";

const ROUTE = resolve(__dirname, "../../../backend/src/scview/api/v1/preflight.py");

function sent(params: Record<string, unknown>): URLSearchParams {
  client.apiFetch.mockReset();
  client.apiFetch.mockResolvedValue({});
  void getRunPreflight("d1", ["cell_type_annotation"], params);
  const url = client.apiFetch.mock.calls[0]![0] as string;
  return new URLSearchParams(url.split("?")[1]);
}

describe("getRunPreflight", () => {
  it("sends CellTypist's groupby and model: without a groupby it counts CellTypist's own clustering", () => {
    const q = sent({
      annotation_method: "celltypist", annotation_groupby: "celltypes", celltypist_model: "Immune_All_High.pkl",
      annotation_target: "celltypes_celltypeAnno",
    });
    expect(q.get("annotation_groupby")).toBe("celltypes");
    expect(q.get("celltypist_model")).toBe("Immune_All_High.pkl");
    expect(q.has("annotation_target")).toBe(false); // not an estimate input
  });

  it("sends only parameters the preflight route takes", () => {
    const route = readFileSync(ROUTE, "utf8");
    const start = route.indexOf("async def dataset_preflight(");
    const body = route.slice(start, route.indexOf("dm: DatasetManager", start));
    const q = sent({
      n_top_genes: 2000, n_comps: 50, n_neighbors: 15, normalization_method: "log", annotation_method: "llm",
      annotation_groupby: "g", celltypist_model: "m", doublet_channel_key: "k", doublet_method: "scrublet",
      clustering_method: "leiden", leiden_iterations: 2, umap_3d: "auto", regress_out: ["a"], ambient_rho: 0.1,
    });
    for (const key of q.keys()) {
      if (key !== "steps") expect(body).toContain(`    ${key}: `);
    }
    expect([...q.keys()].length).toBe(15);
  });
});
