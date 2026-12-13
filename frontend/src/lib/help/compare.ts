/** Help for the Compare panel: Milo's neighbourhood graph. */
export const COMPARE_HELP: Record<string, string> = {
  "joint.combine":
    "Make one column of the joint dataset from one column per dataset, so every cell has a label: a cell type called Celltype in one dataset and cell_line in the other. Each cell keeps its own column's value. The source columns stay as they are. You can import labels into it later, as into a column you made.",
  "joint.combine-prefix":
    "Write the dataset's label before each value (B: parental). Use it when two datasets use one name for different things; leave it off when the same name is the same label. A suggested name that is one of the combined columns becomes name_combined, so that column stays.",
  "milo.graphK":
    "Neighbours per cell of the graph Milo builds its neighbourhoods on. Dataset's uses the dataset's own graph. A number builds a graph just for this run, so the dataset is not changed. A larger k makes bigger neighbourhoods: more cells per sample, more power, less detail. Milo's papers use 20 to 30.",
  "milo.graphPcs":
    "How many principal components that graph is built on. All uses every component the dataset's graph used. Fewer keeps the main structure and drops noise; set it to match a paper (for example 30).",
  "trend.order":
    "The levels in order, the first as the start: Healthy < Mild < Severe. The test asks whether a value rises or falls steadily along this order, with the donors as replicates. It starts from the column's saved order; use the arrows to change it here.",
  "composition.order":
    "Unordered compares the conditions as separate groups. Ordered (trend) treats them as steps on one scale, such as disease severity or dose, and tests each group for a steady rise or fall across them: one test, more power than comparing the levels in pairs.",
  "composition.per-step":
    "How much the share changes from one level to the next along the fitted line: the odds of a cell being of this type multiply by the first number each step, and the mean share moves by the second, in percentage points.",
  "composition.quadratic":
    "Also tests a bend: a share that rises and then falls (or the reverse) across the levels. Its FDR is shown beside the trend's.",
  "de.order":
    "Two groups compares A with B. Ordered (trend) tests, on donor pseudobulk, which genes rise or fall steadily across three or more levels of the column, such as disease severity or dose.",
  "de.per-step":
    "The log2 change in expression from one level to the next along the fitted line; 1 means a doubling per step. With scores, the change per unit of score.",
  "de.quadratic":
    "Also tests a bend: a gene that rises and then falls (or the reverse) across the levels, such as an interferon response that peaks at moderate severity. A rise that levels off bends too, so check the donor plot. A gene can bend without a steady trend. The trend's own results do not change.",
  "de.bend":
    "How far the middle levels sit above the straight line joining the first and last levels, in log2, from the bend part of the fit: + is a peak, - is a dip; 1 means twice the line's value. Bend FDR is the bend test's own, apart from the trend's.",
};
