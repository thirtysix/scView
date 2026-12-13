# Reference for test_pseudobulk_trend.py and test_pseudobulk_bend.py: Rscript trend.R in this folder
# (limma 3.68.1, edgeR 4.x; bend.tsv written with edgeR 4.10.0).
# 20 pseudobulk samples (5 ordered levels x 4 donors, a site per donor), 300 genes. The genes
# scView's filter keeps (10+ counts in at least 4 samples, the smallest level's 4) go in; the
# levels are an ordered factor (contr.poly, optionally with scores) and the .L term is tested:
# voom (TMM) + lmFit + eBayes, and glmQLFit (legacy = FALSE) + glmQLFTest.
suppressPackageStartupMessages({ library(limma); library(edgeR) })
counts <- t(as.matrix(read.delim("counts.tsv", row.names = 1)))
meta <- read.delim("samples.tsv")
counts <- counts[rowSums(counts >= 10) >= 4, ]
lev <- factor(meta$level, ordered = TRUE); site <- factor(meta$site)
out <- list()
for (sc in list(NULL, c(0, 1, 2, 4, 8))) {
  if (!is.null(sc)) contrasts(lev) <- contr.poly(nlevels(lev), scores = sc) else contrasts(lev) <- contr.poly(nlevels(lev))
  for (cov in c(FALSE, TRUE)) {
    X <- if (cov) model.matrix(~site + lev) else model.matrix(~lev)
    y <- calcNormFactors(DGEList(counts))
    tag <- paste(if (is.null(sc)) "rank" else paste(sc, collapse = ","), cov)
    v <- voom(y, X); tt <- topTable(eBayes(lmFit(v, X)), coef = "lev.L", number = Inf, sort.by = "none")
    out[[length(out) + 1]] <- data.frame(method = "voom", scores = if (is.null(sc)) "rank" else paste(sc, collapse = ","),
      cov = cov, gene = rownames(tt), logFC = tt$logFC, stat = tt$t, p = tt$P.Value, padj = tt$adj.P.Val)
    f <- glmQLFit(y, X); q <- topTags(glmQLFTest(f, coef = "lev.L"), n = Inf, sort.by = "none")$table
    out[[length(out) + 1]] <- data.frame(method = "edger_ql", scores = if (is.null(sc)) "rank" else paste(sc, collapse = ","),
      cov = cov, gene = rownames(q), logFC = q$logFC, stat = sign(q$logFC) * sqrt(q$F), p = q$PValue, padj = q$FDR)
  }
}
write.table(do.call(rbind, out), "trend.tsv", sep = "\t", quote = FALSE, row.names = FALSE)

# The bend (v1.02): the .Q term of the same fits, written to bend.tsv: the four cases above, and
# three levels (L1 < L2 < L3, their 12 samples; the filter again at the smallest level's 4).
bend <- list()
cases <- list(list(sc = NULL, cov = FALSE, k = 5), list(sc = NULL, cov = TRUE, k = 5),
              list(sc = c(0, 1, 2, 4, 8), cov = FALSE, k = 5), list(sc = c(0, 1, 2, 4, 8), cov = TRUE, k = 5),
              list(sc = NULL, cov = FALSE, k = 3), list(sc = NULL, cov = TRUE, k = 3))
all_counts <- t(as.matrix(read.delim("counts.tsv", row.names = 1)))
for (cs in cases) {
  keep <- meta$level %in% sort(unique(meta$level))[seq_len(cs$k)]
  m <- meta[keep, ]; cnt <- all_counts[, keep]
  cnt <- cnt[rowSums(cnt >= 10) >= 4, ]
  lev <- factor(m$level, ordered = TRUE); site <- factor(m$site)
  contrasts(lev) <- if (is.null(cs$sc)) contr.poly(cs$k) else contr.poly(cs$k, scores = cs$sc)
  X <- if (cs$cov) model.matrix(~site + lev) else model.matrix(~lev)
  y <- calcNormFactors(DGEList(cnt))
  sc <- if (is.null(cs$sc)) "rank" else paste(cs$sc, collapse = ",")
  v <- voom(y, X); fit <- eBayes(lmFit(v, X))
  for (cf in if (cs$k == 5) "lev.Q" else c("lev.L", "lev.Q")) {  # k = 5 .L: trend.tsv
    tt <- topTable(fit, coef = cf, number = Inf, sort.by = "none")
    bend[[length(bend) + 1]] <- data.frame(method = "voom", scores = sc, cov = cs$cov, k = cs$k, coef = cf,
      gene = rownames(tt), logFC = tt$logFC, stat = tt$t, p = tt$P.Value, padj = tt$adj.P.Val)
  }
  f <- glmQLFit(y, X)
  for (cf in if (cs$k == 5) "lev.Q" else c("lev.L", "lev.Q")) {  # k = 5 .L: trend.tsv
    q <- topTags(glmQLFTest(f, coef = cf), n = Inf, sort.by = "none")$table
    bend[[length(bend) + 1]] <- data.frame(method = "edger_ql", scores = sc, cov = cs$cov, k = cs$k, coef = cf,
      gene = rownames(q), logFC = q$logFC, stat = sign(q$logFC) * sqrt(q$F), p = q$PValue, padj = q$FDR)
  }
}
write.table(do.call(rbind, bend), "bend.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
