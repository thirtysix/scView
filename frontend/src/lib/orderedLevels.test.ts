import { describe, expect, it } from "vitest";
import { moveLevel, orderText, orderedLevels, stepText, trendDirection } from "./orderedLevels";
import type { CompositionGroup, CompositionResult } from "@/api/composition";

describe("ordered levels", () => {
  it("keeps the chosen order, then the column's own order, without the left-out values", () => {
    const values = ["Healthy", "Mild", "Severe", "Critical"];
    expect(orderedLevels(values, [], [])).toEqual(values);
    expect(orderedLevels(values, ["Severe", "Healthy"], [])).toEqual(["Severe", "Healthy", "Mild", "Critical"]);
    expect(orderedLevels(values, ["Gone", "Mild"], ["Critical"])).toEqual(["Mild", "Healthy", "Severe"]);
  });

  it("moves one level a place, and leaves the ends alone", () => {
    expect(moveLevel(["a", "b", "c"], 1, -1)).toEqual(["b", "a", "c"]);
    expect(moveLevel(["a", "b", "c"], 1, 1)).toEqual(["a", "c", "b"]);
    expect(moveLevel(["a", "b", "c"], 0, -1)).toEqual(["a", "b", "c"]);
    expect(moveLevel(["a", "b", "c"], 2, 1)).toEqual(["a", "b", "c"]);
    expect(orderText(["a", "b", "c"])).toBe("a < b < c");
  });

  it("says a step's change as odds and points", () => {
    expect(stepText({ ratio_per_step: 1.3214, points_per_step: 0.84 })).toBe("×1.32 odds, +0.8 points");
    expect(stepText({ ratio_per_step: null, points_per_step: -0.042 })).toBe("−0.04 points");
    expect(stepText({ ratio_per_step: null, points_per_step: null })).toBe("–");
  });

  it("calls a direction only below the FDR threshold", () => {
    const r = { tested: true, fdr_threshold: 0.05 } as CompositionResult;
    const g = (stat: number, fdr: number) => ({ stat, fdr }) as CompositionGroup;
    expect(trendDirection(g(3, 0.01), r)).toBe("rises");
    expect(trendDirection(g(-3, 0.01), r)).toBe("falls");
    expect(trendDirection(g(3, 0.2), r)).toBeNull();
  });
});
