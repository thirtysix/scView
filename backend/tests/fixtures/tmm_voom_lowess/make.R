# Reference numbers for tests/test_tmm_voom_lowess.py: edgeR 5.0.0 / limma 4.0.1 / R 4.6.1 (r2u) run as
# black boxes on data made here (lowess_band.input.tsv: a point placed by a search in Python so that its
# scaled residual sits at u = 0.9995 of the bisquare cutoff). Run from this directory: Rscript make.R
# Only the functions' outputs are used.
suppressPackageStartupMessages({ library(edgeR); library(limma) })
set.seed(20261221)
out <- function(x, name) write.table(format(x, digits = 17), name, sep = "\t", row.names = FALSE,
                                     col.names = FALSE, quote = FALSE)

# TMM with many tied log ratios (low counts): genes x samples
C <- matrix(rpois(4 * 60, rep(rgamma(60, 0.5, 0.4), 4) * rep(c(0.6, 1, 1.4, 2), each = 60)), 60)
C <- C[rowSums(C) > 0, ]
out(C, "tmm_ties.counts.tsv")
out(rbind(normLibSizes(C), normLibSizes(C, refColumn = 4)), "tmm_ties.factors.tsv")

# voom with genes that have no count anywhere: genes x samples, weights genes x samples
mu <- rgamma(80, 0.6, 0.01)
C <- matrix(rnbinom(6 * 80, mu = rep(mu, 6) * rep(c(1, 1.5, 0.7, 1.2, 0.9, 2), each = 80), size = 5), 80)
C[1:10, ] <- 0
X <- cbind(1, rep(0:1, each = 3))
v <- voom(C, X, lib.size = colSums(C))
out(C, "voom_zero.counts.tsv")
out(v$weights, "voom_zero.weights.tsv")

# lowess: columns x, y, fit; parameters in the file name's case list in the test
lw <- function(name, x, y, f, iter, delta = 0.01 * diff(range(x))) {
  fit <- lowess(x, y, f = f, iter = iter, delta = delta)
  o <- order(x)
  out(cbind(x[o], y[o], fit$y), paste0("lowess_", name, ".tsv"))
}
x <- runif(800, -3, 3); lw("regular", x, sin(x) + rnorm(800, sd = 0.3), 0.5, 3)
x <- runif(100); y <- 3 * x + 1; y[c(5, 50)] <- y[c(5, 50)] + 4; lw("line", x, y, 0.5, 3)  # stops at once
x <- c(rep(0, 30), runif(70)); lw("pile", x, rnorm(100) + x, 0.2, 3)  # h = 0 at the pile
x <- c(0, 0, 0, 0, 0.03, 0.06, 10:33); lw("flat", x, c(0, 0, 0, 0, 1, rep(0, 25)), 0.2, 0, 0)  # local mean
x <- rnorm(500); lw("delta", x, sin(x) + rnorm(500, sd = 0.3), 0.4, 2, 0.3)
b <- read.table("lowess_band.input.tsv"); lw("band", b[, 1], b[, 2], 0.3, 1, 0)

# TMM reference when the median upper quartile is (near) zero: 3 of 5 samples sparse, drawn until the
# "upper quartile nearest the mean" sample differs from the largest sum of sqrt(counts)
repeat {
  C <- matrix(rpois(5 * 300, rep(c(0.1, 3, 0.1, 6, 0.1), each = 300) * rgamma(300, 0.5, 0.5)), 300)
  C <- C[rowSums(C) > 0, ]
  uq <- apply(t(t(C) / colSums(C)), 2, quantile, 0.75)
  if (median(uq) == 0 && which.min(abs(uq - mean(uq))) != which.max(colSums(sqrt(C)))) break
}
out(C, "tmm_sparse.counts.tsv")
out(rbind(normLibSizes(C)), "tmm_sparse.factors.tsv")
