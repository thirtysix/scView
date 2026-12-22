/** Renders a co-pilot citation tag (e.g. "lit:PMID:123", "result:markers:B")
 *  as a compact chip. Literature chips link to PubMed; result chips are
 *  clickable (handled by the parent, which jumps to the cluster/gene); others
 *  are subtle, non-interactive chips that de-noise the inline brackets. */

const base =
  "mx-0.5 inline-flex items-center rounded px-1 py-0 align-baseline text-[10px] font-medium";

// Kinds whose every stored result the co-pilot cites by id (backend core/result_facts.py).
const STORED_KINDS = new Set([
  "pseudobulk", "composition", "cytokines", "communication", "milo", "milode", "deaudit", "mixscape",
  "cellde", "communication_compare", "merge_check", "count_split", "tfmotifs", "atacmotifs", "chromvar", "offtarget",
]);
// Kinds whose tag does not read as words on a chip.
const KIND_LABELS: Record<string, string> = {
  cellde: "DE", communication_compare: "communication change", merge_check: "merge check", count_split: "count split",
  tfmotifs: "TF motifs", atacmotifs: "motifs in peaks", chromvar: "chromVAR", offtarget: "off-target",
};

function shortLabel(tag: string): string {
  const parts = tag.split(":");
  const head = parts[0] ?? tag;
  const kind = head.toLowerCase().trim();
  if (kind === "lit" && parts[1] === "PMID") return `PMID ${parts[2] ?? ""}`;
  // result:qc:<column>[:<cluster>] — a cluster's QC numbers, or the whole table.
  if (kind === "result" && parts[1] === "qc")
    return parts.length > 3 ? `QC ${parts.slice(3).join(":")}` : "cluster QC";
  // result:<kind>:<id>: one of several stored results of a kind (core/result_facts.py)
  if (kind === "result" && STORED_KINDS.has(parts[1] ?? "") && /^[0-9a-f]{8}$/.test(parts[2] ?? ""))
    return KIND_LABELS[parts[1] ?? ""] ?? parts[1] ?? "result";
  if (kind === "result") return parts.slice(2).join(":") || parts[1] || "result";
  if (kind === "qc") return parts[1] ?? "QC"; // a QC-report fact, e.g. qc:mito
  if (kind === "doc") return "docs";
  if (kind === "app") return parts[1] ?? "app";
  if (kind === "dataset") return parts[1] ?? "dataset";
  if (kind === "preprocessing") return "QC state";
  if (kind === "provenance") return "steps";
  // Reformatted / unknown kinds the model sometimes emits — clean short label.
  if (kind.includes("cell")) return "cell type";
  if (kind.includes("marker")) return "markers";
  if (kind.includes("enrich")) return "enrichment";
  if (kind.includes("group")) return "groups";
  if (kind.includes("step")) return "steps";
  return head.length > 18 ? head.slice(0, 16) + "…" : head;
}

/** A data-referencing citation (clickable → jump to the cluster/gene), even when
 *  the model reformatted the tag's prefix. */
function isDataCitation(tag: string): boolean {
  const kind = (tag.split(":")[0] ?? "").toLowerCase();
  return tag.startsWith("result:") || /cell|marker|cluster|group|enrich/.test(kind);
}

export function CitationChip({
  tag,
  onClick,
}: {
  tag: string;
  onClick?: (tag: string) => void;
}) {
  const label = shortLabel(tag);

  // Literature → external PubMed link.
  const pmid = /^lit:PMID:(\d+)/.exec(tag);
  if (pmid) {
    return (
      <a
        href={`https://pubmed.ncbi.nlm.nih.gov/${pmid[1]}/`}
        target="_blank"
        rel="noopener noreferrer"
        title={`Open ${tag} on PubMed`}
        className={`${base} bg-emerald-50 text-emerald-700 hover:bg-emerald-100`}
      >
        {label}
      </a>
    );
  }

  // Data citation → clickable (parent navigates to the cluster/gene).
  if (isDataCitation(tag) && onClick) {
    return (
      <button
        type="button"
        onClick={() => onClick(tag)}
        title={`Show ${tag} in the Unified View`}
        className={`${base} cursor-pointer bg-primary/10 text-primary hover:bg-primary/20`}
      >
        {label}
      </button>
    );
  }

  // Everything else → subtle, non-interactive.
  return (
    <span title={tag} className={`${base} bg-muted text-muted-foreground`}>
      {label}
    </span>
  );
}
