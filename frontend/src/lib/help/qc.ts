/** Help for the QC cards outside Unified View (Data Assessment). Keys: `<card>.<thing>`. */
export const QC_HELP: Record<string, string> = {
  "subset.source":
    "This dataset was made from some cells of another one. Its parent_ columns are the parent's clusters and annotations, kept to compare with its own clusters once it is processed. UMAP (parent) is where its cells sat in the parent's UMAP.",
  "markerdb.tissue":
    "Database types described only in other organs are left out of the best types, so a kidney cluster is not offered a colon type. Immune, blood, vessel and stromal types, and types described across many tissues, stay. A label's own verdict is not affected.",
  "evidence.section":
    "Why each cluster was labelled or flagged, from the numbers scView's own rules read. Plain evidence, never a probability: a probability model was tested on benchmark clusters and did worse than these rules.",
  "evidence.markers":
    "How well the cluster's top markers match the best cell type in the marker databases, against random gene lists of the same size. The bar is beating 9 of 10 of them: 1 in 10 random lists reach the p shown. Markers that fall short go to AI annotation with a note saying so.",
  "evidence.qc":
    "Median genes and mitochondrial share per cell against the typical cluster (the median across clusters), with the cluster QC flags that fired. Few genes with high mito, or very high mito, marks damaged cells, which AI annotation labels Low-quality cells.",
  "evidence.doublet":
    "Most of the cluster's top markers belong to two other clusters, and its cells carry more RNA than either, as doublets of the two would. It can also be a real state between them: check both clusters' markers in it.",
  "evidence.content":
    "Most of the cluster's top markers belong to one other cluster, yet its cells carry far less RNA: the same cells damaged or losing RNA, or droplets of ambient RNA, split off by sequencing depth. A caution, not a label: check its genes per cell and its markers against that cluster.",
  "evidence.makeup":
    "What leads the cluster's marker list. Sex genes (XIST, Y genes) first: cells of one sex or donor split from their type. Mostly small RNAs, pseudogenes or unnamed genes: a technical cluster more likely than a cell type. A caution, not a label.",
  "evidence.cnv":
    "The share of the cluster's cells in CNV-high clusters of the saved copy-number result (Unified View > Copy number). Mostly CNV-high marks likely tumour cells: scView never labels such a cluster Low-quality cells. Inferred from expression, not a diagnosis.",
  "evidence.absent":
    "A gene the label's cell type lacks, by its textbook definition (plasma cells lose MS4A1, T cells have no CD19), is in at least half of the cluster's cells. The cluster may be another type, a mixture, or the label may rest on genes two types share. The genes and their sources are a small curated table.",
  "clusterqc.mito_cells":
    "Share of the cluster's cells with any mitochondrial read. In nuclei the median cell has none, so a median of 0% hides contamination; a cluster where far more nuclei carry mito reads has cytoplasm or whole cells in it. Hover a value for its mean share of reads.",
  "evidence.types":
    "Marker database types that match the cluster's markers, as shares of the evidence: how the database scores split between types, summed up the Cell Ontology. Not the chance that the cells are that type. Shown for named groupings only.",
  "qc.libraries":
    "A sample sequenced as two or more libraries should give the same cell types and a similar depth in each. Each pair of its libraries is compared with the spread between different samples alike in condition, tissue and sex, and flagged above 9 in 10 of those. Libraries under 200 cells are listed, not judged.",
  "qc.libraries-differ":
    "Two libraries of this sample hold a different mix of cell types (or depth) than different samples alike in condition, tissue and sex usually do. One library may hold another sample's cells, or its capture failed. Compare its cell types and markers with the other library before pooling them; the numbers are under the table.",
  "hashing.split_by":
    "Call the tags within each lane or channel, on the tags it has counts for. Use it when lanes were counted against different tag panels: a tag that is 0 in a whole lane breaks a call over all cells. The suggested column is the one whose lanes explain those zeros.",
  "labelimport.card":
    "Bring per-cell labels from a table into a label column, new or made here before: an author annotation from GEO or a collaborator's file, one row per cell with its name and label. Check the match first: it says how many rows name a cell here, which do not, and which cells the table leaves out.",
  "labelimport.barcodes":
    "The table's column of cell names, written as this dataset names its cells (barcode, sample prefix and all). With none, row 1 labels the first cell and so on: only safe when the table has exactly this dataset's cells in this order.",
  "labelimport.target":
    "Where the labels go: a new column (cells the table leaves out are Unassigned) or a label column made here before (a joint embedding's combined column too). Into an existing one, the matched cells get the table's label and every other cell keeps its own; the check says how many change. Author and scView columns cannot be written.",
  "labelimport.sample":
    "By order, row 1 labels the first cell. A table whose samples come in another order has the right row count and labels every cell wrongly, so the rows are checked sample by sample against the dataset's column with the same values. Pick the table's sample column, or let it find one.",
  "labelimport.strip":
    "Match AAACCTG-1 and AAACCTG.1 to AAACCTG: removes a '-1' or '.1' ending from the names on both sides. Use it when the check says most rows would match without it.",
  "labelimport.min-match":
    "The import is refused when fewer of the table's labelled rows than this name a cell here, since a table whose names are written differently would label almost nothing. Lower it only when the table also holds cells of other datasets.",
  "evidence.decision":
    "The label scView gave the cluster itself, without asking the AI, or would give it in an AI annotation. Fixed rules on the numbers above, not a model.",
  "mapping.receptor-genes":
    "B and T cells each express the V genes of their own receptor (IGHV, IGKV, TRBV ...). Among the variable genes they pull a cell toward reference cells sharing its V gene, not its type. Leaving out the V, D and J genes of both datasets is the default; constant genes (IGHM, IGKC, TRAC) stay unless you choose otherwise.",
  "run.receptor-genes":
    "B and T cells each express the V genes of their own receptor (IGHV, IGKV, TRBV ...). When they are among the variable genes, clusters of one cell type can split by clone. Leaving out the V, D and J genes is the default; constant genes (IGHM, IGKC, TRAC) carry isotype and lineage and stay unless you choose otherwise.",
};
