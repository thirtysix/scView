import { describe, it, expect } from "vitest";
import { bannerText, chipText, chipTitle, computeText, isBusy, isHeld, waitText } from "./datasetActivity";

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

  it("names work that has the dataset to itself and says itself (pseudotime, PAGA)", () => {
    // QA round 13: a pseudotime on 647k cells ran for minutes; the chip said "running" and the
    // banner "A pipeline run is working on this dataset (preparing or saving)".
    const dpt = { ...run(null), compute: [{ kind: "pseudotime", label: "Pseudotime", started: "2026-12-11T10:00:00+00:00" }] };
    expect(chipText(dpt)).toBe("running: Pseudotime");
    expect(waitText(dpt)).toBe("Waiting for Pseudotime to finish");
    expect(bannerText(dpt)).toMatch(/^Pseudotime is working on this dataset\. The cards here wait for it/);
    // a pipeline run on a step still names its step
    expect(chipText({ ...dpt, run: { step: "pca", cancelling: false } })).toBe("running: PCA");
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

  it("names a long computation that holds no lock in the chip, not in a waiting card", () => {
    // v0.92 live check: copy number ran for minutes with "ready" in the header.
    const started = "2026-12-04T10:00:00+00:00";
    const now = Date.parse("2026-12-04T10:03:30Z");
    const cnv = { ...idle, compute: [{ kind: "cnv", label: "Copy number", started }] };
    expect(chipText(cnv)).toBe("running: Copy number");
    expect(isBusy(cnv) && !isHeld(cnv)).toBe(true);
    expect(computeText(cnv, now)).toBe(
      "Running on this dataset: Copy number (3 min). Its result is saved when it ends; other views still answer meanwhile.");
    expect(chipTitle(cnv, now)).toBe(computeText(cnv, now));
    // the Data Assessment requests do not wait for it: no banner, no waiting text
    expect([waitText(cnv), bannerText(cnv)]).toEqual([null, null]);

    const two = { ...cnv, compute: [...cnv.compute, { kind: "merge_check", label: "Merge check", started }] };
    expect(chipText(two)).toBe("running: Copy number +1");
    expect(computeText(two, Date.parse(started))).toMatch(/^Running on this dataset: Copy number \(under a minute\), Merge check/);
  });

  it("puts a run first, and names the computation while an edit is saved", () => {
    const compute = [{ kind: "cnv", label: "Copy number", started: "2026-12-04T10:00:00Z" }];
    expect(chipText({ ...run("pca"), compute })).toBe("running: PCA");
    const saving = { ...idle, edit: true, compute };
    expect(chipText(saving)).toBe("running: Copy number");
    expect(chipTitle(saving)).toBe(waitText(saving));
    expect(bannerText(saving)).toMatch(/^Another change to this dataset is being saved \(running now: Copy number\)\./);
    expect(isBusy({ ...idle, compute: [] })).toBe(false);
  });
});
