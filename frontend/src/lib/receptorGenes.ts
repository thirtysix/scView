/**
 * The variable-gene step's immune receptor rule (backend core/receptor_genes.py) as History
 * and recipe chips: which rule ran, the genes it left out, how many variable genes were kept.
 */

const LIST_SHOWN = 8;

const MODE_TEXT: Record<string, string> = {
  vdj: "immune receptor V, D, J genes left out",
  vdj_constant: "immune receptor V, D, J and constant genes left out",
  off: "immune receptor genes kept",
};

/** A chip for a receptor-rule param, "" for one not worth a chip, null for any other param. */
export function receptorParamText(key: string, value: unknown): string | null {
  if (key === "hvg_exclude_receptor") return MODE_TEXT[String(value)] ?? `immune receptor genes: ${String(value)}`;
  if (key === "receptor_genes_left_out" && Array.isArray(value)) {
    const more = value.length > LIST_SHOWN ? `, ... (${value.length.toLocaleString()})` : "";
    return `left out: ${value.slice(0, LIST_SHOWN).join(", ")}${more}`;
  }
  if (key === "n_receptor_genes_left_out")
    return Number(value) === 0 ? "none of them was a variable gene" : "";
  if (key === "receptor_genes_variable") {
    const n = Number(value);
    return n > 0 ? `${n.toLocaleString()} receptor V, D, J gene${n === 1 ? "" : "s"} among the variable genes` : "";
  }
  if (key === "n_variable_genes") return `${Number(value).toLocaleString()} variable genes kept`;
  return null;
}
