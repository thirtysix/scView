import { describe, it, expect } from "vitest";
import { bannerText, chipText, isHeld, waitText } from "./datasetActivity";

const idle = { dataset_id: "d", run: null, edit: false };
const run = (step: string | null, cancelling = false) => ({ dataset_id: "d", run: { step, cancelling }, edit: false });

describe("what a page says while a run or an edit holds the dataset", () => {
  it("names the run's step in words", () => {
    expect(waitText(run("clustering"))).toBe("Waiting for the run to finish (now: Clustering)");
    expect(chipText(run("highly_variable_genes"))).toBe("running: Highly variable genes");
    expect(bannerText(run("embeddings"))).toMatch(/^A pipeline run is working on this dataset \(now: UMAP\)\./);
  });

  it("says the run without a step before its first and while it saves", () => {
    expect(waitText(run(null))).toBe("Waiting for the run to finish");
    expect(chipText(run(null))).toBe("running");
    expect(bannerText(run(null))).toMatch(/\(preparing or saving\)/);
    expect(waitText(run("pca", true))).toBe("Waiting for the run to stop");
  });

  it("says another change being saved, and nothing when idle", () => {
    const edit = { ...idle, edit: true };
    expect(isHeld(edit) && chipText(edit) === "saving").toBe(true);
    expect(waitText(edit)).toMatch(/another change to this dataset/);
    for (const a of [idle, null, undefined]) {
      expect(isHeld(a)).toBe(false);
      expect([waitText(a), chipText(a), bannerText(a)]).toEqual([null, null, null]);
    }
  });
});
