# Reference for test_composition_trend.py: Rscript limma_trend.R in this folder (limma 3.68.1).
# Ordered conditions as R codes an ordered factor (contr.poly, optionally with scores), the
# per-sample logit / arcsin-sqrt shares, lmFit + eBayes(robust = TRUE), the .L and .Q terms.
library(limma)
cases <- list(
  list(tag = "unpaired", tr = "logit", cov = FALSE, scores = NULL, paired = FALSE),
  list(tag = "unpaired", tr = "logit", cov = TRUE, scores = NULL, paired = FALSE),
  list(tag = "unpaired", tr = "asin", cov = FALSE, scores = c(0, 1, 2, 4, 8), paired = FALSE),
  list(tag = "unpaired", tr = "logit", cov = TRUE, scores = c(0, 1, 2, 4, 8), paired = FALSE),
  list(tag = "paired", tr = "logit", cov = FALSE, scores = NULL, paired = TRUE)
)
out <- list()
for (cs in cases) {
  M <- read.delim(paste0(cs$tag, ".tsv"), row.names = 1)
  site <- factor(M$site); M <- as.matrix(M[, -1])
  lev <- factor(sub("__.*", "", rownames(M)), ordered = TRUE)
  donor <- factor(sub(".*__", "", rownames(M)))
  if (!is.null(cs$scores)) contrasts(lev) <- contr.poly(nlevels(lev), scores = cs$scores)
  if (cs$tr == "logit") { p <- (M + 0.5) / rowSums(M + 0.5); y <- t(log(p / (1 - p))) } else
    y <- t(asin(sqrt(M / rowSums(M))))
  X <- if (cs$paired) model.matrix(~lev + donor) else if (cs$cov) model.matrix(~lev + site) else model.matrix(~lev)
  f <- eBayes(lmFit(y, X), robust = TRUE)
  sc <- if (is.null(cs$scores)) "rank" else paste(cs$scores, collapse = ",")
  out[[length(out) + 1]] <- data.frame(
    tag = cs$tag, tr = cs$tr, cov = cs$cov, scores = sc, g = rownames(y),
    tL = f$t[, "lev.L"], pL = f$p.value[, "lev.L"], coefL = f$coefficients[, "lev.L"],
    tQ = f$t[, "lev.Q"], pQ = f$p.value[, "lev.Q"], dfp = f$df.prior)
}
write.table(do.call(rbind, out), "limma_trend.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
cat(capture.output(print(contr.poly(4))), sep = "\n")
