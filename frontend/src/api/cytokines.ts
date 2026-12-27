import { apiFetch } from "./client";

/** Cytokine response (CytoSig): backend core/cytokine_activity.py. */
export interface CytokineRequest {
  mode: "groups" | "conditions";
  /** groups: required; conditions: optional ("" = all cells as one group). */
  groupby?: string;
  reference?: "rest" | "all";
  condition?: string;
  /** conditions: the TEST value (profile = a minus b). The ligand-receptor compare has a as the baseline. */
  a?: string;
  /** conditions: the BASELINE value. */
  b?: string;
  /** conditions: the donor or sample column of the test across donors ("" = detected). */
  sample_key?: string;
  n_permutations?: number;
}

/** conditions: the same comparison tested on each donor's own response (groups x cytokines; null = not tested). */
export interface CytokineDonors {
  key: string;
  tested: boolean;
  groups: {
    group: string;
    n_a: number;
    n_b: number;
    design: "paired" | "unpaired" | null;
    n_pairs?: number;
    reason?: string;
  }[];
  t: (number | null)[][];
  p: (number | null)[][];
  fdr: (number | null)[][];
  difference: (number | null)[][];
  /** Pairs moving the mean's way, per cytokine; null for a group not paired. */
  agree: (number[] | null)[];
  alpha: number;
  /** Why the values are not independent replicates; no verdict is then given. */
  repeated?: string;
}

export interface CytokineTop {
  group: string;
  /** The 5 highest z, strongest first. */
  cytokines: {
    cytokine: string;
    z: number;
    p: number;
    donor_fdr?: number | null;
    /** The test across donors: FDR < 0.05 the same way, the other way, or neither; null = not judged. */
    across?: "holds" | "opposite" | "not shown" | null;
    agree?: number;
  }[];
}

export interface CytokineResult {
  mode: "groups" | "conditions";
  groupby: string | null;
  reference: "rest" | "all";
  condition: string | null;
  a: string | null;
  b: string | null;
  /** = a and b by role, null per group (absent from older backends). */
  test?: string | null;
  baseline?: string | null;
  cytokines: string[];
  groups: string[];
  /** Cells per group: [n] (groups) or [n_a, n_b] (conditions). */
  group_cells: number[][];
  skipped: { group: string; reason: string }[];
  n_shared_genes: number;
  n_signature_genes: number;
  /** groups x cytokines */
  z: number[][];
  p: number[][];
  coef: number[][];
  top: CytokineTop[];
  lambda: number;
  n_permutations: number;
  species: string;
  mapped_by: string;
  matrix_source: string;
  citation: string;
  source_url: string;
  licence: string;
  /** conditions: the test across donors, and what it rests on or why there is none (absent from older results). */
  donors?: CytokineDonors;
  donor_note?: string | null;
  elapsed_seconds: number;
  reused: boolean;
}

export async function getCytokineActivity(datasetId: string, body: CytokineRequest): Promise<CytokineResult> {
  return apiFetch<CytokineResult>(`/datasets/${datasetId}/cytokines/activity`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}
