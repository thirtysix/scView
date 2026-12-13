import { describe, expect, it } from "vitest";

import { paramChips } from "@/lib/provenanceParams";
import { receptorParamText } from "@/lib/receptorGenes";

describe("receptor gene chips", () => {
  it("say the rule, the genes left out and the genes kept", () => {
    const names = Array.from({ length: 120 }, (_, i) => `IGHV${i}`);
    const chips = paramChips({
      step: "highly_variable_genes",
      params: { n_top_genes: 2000, hvg_exclude_receptor: "vdj", receptor_genes_left_out: names,
        n_receptor_genes_left_out: 120, n_variable_genes: 1880 },
    });
    const text = chips.map(([, t]) => t);
    expect(text).toContain("immune receptor V, D, J genes left out");
    expect(text).toContain("left out: IGHV0, IGHV1, IGHV2, IGHV3, IGHV4, IGHV5, IGHV6, IGHV7, ... (120)");
    expect(text).toContain("1,880 variable genes kept");
    expect(chips.map(([k]) => k)).not.toContain("n_receptor_genes_left_out");
  });

  it("say when the rule was off and V genes were chosen", () => {
    expect(receptorParamText("hvg_exclude_receptor", "off")).toBe("immune receptor genes kept");
    expect(receptorParamText("receptor_genes_variable", 12)).toBe("12 receptor V, D, J genes among the variable genes");
    expect(receptorParamText("receptor_genes_variable", 0)).toBe("");
    expect(receptorParamText("n_receptor_genes_left_out", 0)).toBe("none of them was a variable gene");
    expect(receptorParamText("n_top_genes", 2000)).toBeNull();
  });
});
