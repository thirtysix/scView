# Reference numbers for tests/test_edger_ql.py: R 4.6.1, edgeR 5.0.0 / limma 4.0.1 (rocker/r2u), on
# small simulated pseudobulk-like data. Run from this directory:
#   Rscript edger_ql.R
# Writes <case>.counts.tsv (genes x samples), <case>.design.tsv, <case>.genes.tsv (per gene),
# <case>.fit.tsv (per fit). Only edgeR's outputs are used; no edgeR code is copied anywhere.
# History: first written with edgeR 4.6.3 / limma 3.64.3, robust cases added with edgeR 4.10.0 /
# limma 3.68.1. Regenerated 2026-12-21 with edgeR 5.0.0 / limma 4.0.1: the counts are identical, the
# plain fits move by <= 1.4e-5 relative, and the robust fits change because limma 4.0.1 computes
# each value's outlier chance under the robust fit (fitFDistUnequalDF1 changelog).
suppressPackageStartupMessages({ library(edgeR); library(limma) })
set.seed(20261104)
nb <- function(mu, phi) matrix(rnbinom(length(mu), mu = mu, size = 1 / phi), nrow(mu))

write_case <- function(name, C, X, coef, robust = FALSE, data = TRUE) {
  keep <- rowSums(C) > 0
  C <- C[keep, , drop = FALSE]; dimnames(C) <- NULL
  y <- normLibSizes(DGEList(C))
  fit <- glmQLFit(y, X, robust = robust)
  res <- glmQLFTest(fit, coef = coef)
  tt <- topTags(res, n = Inf, sort.by = "none")$table
  if (data) {
    write.table(C, paste0(name, ".counts.tsv"), sep = "\t", row.names = FALSE, col.names = FALSE)
    write.table(X, paste0(name, ".design.tsv"), sep = "\t", row.names = FALSE, col.names = FALSE)
  }
  g <- data.frame(AveLogCPM = fit$AveLogCPM, logFC = tt$logFC, F = tt$F, PValue = tt$PValue, FDR = tt$FDR,
                  s2_prior = fit$s2.prior, s2_post = fit$s2.post, df_prior = rep_len(fit$df.prior, nrow(C)),
                  df_residual_adj = fit$df.residual.adj, deviance_adj = fit$deviance.adj)
  write.table(format(g, digits = 12), paste0(name, ".genes.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
  f <- data.frame(coef = coef, robust = robust, dispersion = fit$dispersion[1], average_ql = fit$average.ql.dispersion,
                  norm_factors = paste(format(y$samples$norm.factors, digits = 15), collapse = ","))
  write.table(f, paste0(name, ".fit.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
}

# two groups 4 v 4: means from 0.05 to ~3000, gene-wise biological variation, 10% DE,
# 8% of genes silent in group b
G <- 400; n <- 8; g <- rep(0:1, each = 4)
mu0 <- exp(rnorm(G, 1.5, 2)); lfc <- ifelse(runif(G) < 0.1, rnorm(G, 0, 1.5), 0)
lib <- exp(rnorm(n, 0, 0.3)); phi <- 0.12 * exp(rnorm(G, 0, 0.5))
M <- outer(mu0, lib) * exp(outer(lfc, g))
C <- nb(M, phi)
C[runif(G) < 0.08, g == 1] <- 0
write_case("two_group", C, model.matrix(~factor(g)), 2)
write_case("two_group_robust", C, model.matrix(~factor(g)), 2, robust = TRUE, data = FALSE)

# very low counts, 3 v 3
G <- 300; n <- 6; g <- rep(0:1, each = 3)
mu0 <- exp(rnorm(G, -0.5, 1.2)); lib <- exp(rnorm(n, 0, 0.3))
C <- nb(outer(mu0, lib), 0.3)
write_case("low", C, model.matrix(~factor(g)), 2)

# paired: 4 donors x 2 conditions (not a one-way layout)
G <- 400; donor <- factor(rep(1:4, each = 2)); cond <- rep(0:1, 4)
mu0 <- exp(rnorm(G, 2, 1.8)); deff <- exp(matrix(rnorm(G * 4, 0, 0.5), G))[, as.integer(donor)]
lfc <- ifelse(runif(G) < 0.1, rnorm(G, 0, 1.2), 0)
C <- nb(mu0 * deff * exp(outer(lfc, cond)) * rep(exp(rnorm(8, 0, 0.3)), each = G), 0.05)
# A gene with one nonzero count is fitted exactly: its residual df is round-off (R ~1e-14, the port
# ~1e-14 to 3e-8), so whether it clears the average-QL trend's df floor depends on the CPU. Left out
# (pseudobulk DE's count filter never passes such a gene). Regenerated with edgeR 4.10.0 / limma
# 3.68.1, which reproduce the 4.6.3 numbers of the other cases to ~1e-10.
C <- C[rowSums(C > 0) >= 2, , drop = FALSE]
write_case("paired", C, model.matrix(~donor + cond), 5)
write_case("paired_robust", C, model.matrix(~donor + cond), 5, robust = TRUE, data = FALSE)

# group + continuous covariate, testing the covariate
G <- 400; n <- 10; g <- rep(0:1, each = 5); z <- rnorm(n)
mu0 <- exp(rnorm(G, 2, 1.8)); b <- ifelse(runif(G) < 0.1, rnorm(G, 0, 0.8), 0)
C <- nb(mu0 * exp(outer(b, z)) * rep(exp(rnorm(n, 0, 0.3)), each = G), 0.1)
write_case("covariate", C, model.matrix(~factor(g) + z), 3)
write_case("covariate_robust", C, model.matrix(~factor(g) + z), 3, robust = TRUE, data = FALSE)

# robust=TRUE as miloR calls glmQLFit: 3 v 3 with 4% hypervariable genes (dispersion x 15) and
# 3% that are nearly constant (dispersion / 50), so outliers sit on both sides of the trend
G <- 500; n <- 6; g <- rep(0:1, each = 3)
mu0 <- exp(rnorm(G, 2.5, 1.5)); lfc <- ifelse(runif(G) < 0.1, rnorm(G, 0, 1.5), 0)
phi <- 0.08 * exp(rnorm(G, 0, 0.3)); u <- runif(G)
phi[u < 0.04] <- phi[u < 0.04] * 15; phi[u > 0.97] <- phi[u > 0.97] / 50
M <- outer(mu0, exp(rnorm(n, 0, 0.3))) * exp(outer(lfc, g))
C <- matrix(rnbinom(length(M), mu = M, size = 1 / rep(phi, n)), G)
C <- C[rowSums(C > 0) >= 2, , drop = FALSE]
write_case("outliers", C, model.matrix(~factor(g)), 2)
write_case("outliers_robust", C, model.matrix(~factor(g)), 2, robust = TRUE, data = FALSE)
# limma's fitFDistUnequalDF1(robust = TRUE) itself, on scaled F draws with a trend in a covariate:
# outliers on both sides, some df below 0.01 (left out of the fit), and one case with no outlier
# below the 0.3 FDR cut (the plain fit back, no per-value df)
fitf <- function(case, n, d2, k, tiny) {
  df1 <- runif(n, 0.3, 12); cov <- rnorm(n)
  x <- exp(0.3 * cov) * rf(n, df1, d2)
  if (k > 0) { j <- sample(n, k); x[j] <- x[j] * exp(c(-1, 1)[1 + (seq_len(k) %% 2)] * runif(k, 3, 5)) }
  if (tiny > 0) df1[sample(n, tiny)] <- runif(tiny, 0, 0.009)
  r <- limma:::fitFDistUnequalDF1(x, df1, covariate = cov, robust = TRUE)
  data.frame(case = case, x = x, df1 = df1, cov = cov, scale = r$scale, df2 = r$df2,
             shrunk = if (is.null(r$df2.shrunk)) r$df2 else r$df2.shrunk)
}
set.seed(20261123)
ff <- rbind(fitf(1, 300, 20, 8, 0), fitf(2, 200, 60, 6, 5), fitf(3, 60, 10, 0, 0))
write.table(format(ff, digits = 15), "fitf_robust.tsv", sep = "\t", row.names = FALSE, quote = FALSE)
cat(R.version.string, "edgeR", as.character(packageVersion("edgeR")), "limma", as.character(packageVersion("limma")), "\n")

# Milo-like neighbourhood counts, 4 v 4 samples: cells per neighbourhood ~ 15-300, most
# neighbourhoods hold one condition's cells only (a state present in one condition), a few are
# hypervariable across samples; library size = cells counted per sample. robust TRUE (miloR) and FALSE.
set.seed(20261221)
G <- 400; n <- 8; g <- rep(0:1, each = 4)
mu0 <- exp(runif(G, log(15), log(300))) / 4
kind <- sample(c("a", "b", "mixed"), G, replace = TRUE, prob = c(0.3, 0.3, 0.4))
lfc <- ifelse(kind == "mixed", rnorm(G, 0, 0.5), 0)
M <- outer(mu0, exp(rnorm(n, 0, 0.2))) * exp(outer(lfc, g))
M[kind == "a", g == 1] <- M[kind == "a", g == 1] * 0.01
M[kind == "b", g == 0] <- M[kind == "b", g == 0] * 0.01
phi <- 0.05 * exp(rnorm(G, 0, 0.4)); hv <- runif(G) < 0.05; phi[hv] <- phi[hv] * 12
C <- matrix(rnbinom(length(M), mu = M, size = 1 / rep(phi, n)), G)
C <- C[rowSums(C) > 0, , drop = FALSE]
write_case("milo_like", C, model.matrix(~factor(g)), 2)
write_case("milo_like_robust", C, model.matrix(~factor(g)), 2, robust = TRUE, data = FALSE)
cat("milo_like: ", nrow(C), "neighbourhoods,", sum(rowSums(C[, g == 0]) == 0 | rowSums(C[, g == 1]) == 0), "with no cell of one condition\n")

# The same kind of counts with the donors as blocks (~ donor + condition, Milo's paired design, not a one-way
# layout): in a neighbourhood with no cell of one condition the condition coefficient diverges, and the
# Cox-Reid common dispersion then depends on where edgeR's GLM iterations stop.
set.seed(20261222)
G <- 200; donor <- factor(rep(1:4, 2)); cond <- rep(0:1, each = 4)
mu0 <- exp(runif(G, log(15), log(300))) / 4
kind <- sample(c("a", "b", "mixed"), G, replace = TRUE, prob = c(0.3, 0.3, 0.4))
lfc <- ifelse(kind == "mixed", rnorm(G, 0, 0.5), 0)
M <- outer(mu0, exp(rnorm(8, 0, 0.2))) * exp(outer(lfc, cond)) * exp(matrix(rnorm(G * 4, 0, 0.4), G))[, as.integer(donor)]
M[kind == "a", cond == 1] <- M[kind == "a", cond == 1] * 0.005
M[kind == "b", cond == 0] <- M[kind == "b", cond == 0] * 0.005
C <- matrix(rnbinom(length(M), mu = M, size = 1 / 0.05), G)
write_case("milo_paired", C, model.matrix(~donor + cond), 5)
write_case("milo_paired_robust", C, model.matrix(~donor + cond), 5, robust = TRUE, data = FALSE)
cat("milo_paired: ", nrow(C), "neighbourhoods,", sum(rowSums(C[, cond == 0]) == 0 | rowSums(C[, cond == 1]) == 0), "with no cell of one condition\n")
# cells left in the empty condition when mglmLevenberg stops (offsets log library size, dispersion 0.05)
mu <- mglmLevenberg(C, model.matrix(~donor + cond), dispersion = 0.05, offset = log(colSums(C)))$fitted.values
a0 <- rowSums(C[, cond == 0]) == 0; b0 <- rowSums(C[, cond == 1]) == 0
left <- ifelse(a0, rowSums(mu[, cond == 0]), ifelse(b0, rowSums(mu[, cond == 1]), NaN))
write.table(data.frame(left = format(left, digits = 12)), "milo_paired.left.tsv", sep = "\t", row.names = FALSE, quote = FALSE)

# mglmLevenberg's iterates (maxit = 1..6, and run to its end = 200) for skewed counts whose first steps
# overshoot, so the damping has to grow: donors as blocks, 4 donors x 2 conditions, dispersion 0.05
Y <- rbind(c(0, 39, 0, 0, 0, 0, 39, 0), c(0, 19, 0, 3, 0, 0, 2, 3), c(0, 2, 0, 25, 0, 0, 0, 2),
           c(0, 0, 3, 0, 19, 0, 1, 0), c(0, 27, 0, 0, 0, 2, 0, 1), c(0, 0, 0, 2, 0, 0, 169, 0))
lib <- c(300, 2000, 900, 5000, 1500, 400, 7000, 1000)
steps <- do.call(rbind, lapply(c(1:6, 200), function(k) {
  mu <- mglmLevenberg(Y, model.matrix(~donor + cond), dispersion = 0.05, offset = log(lib), maxit = k)$fitted.values
  data.frame(maxit = k, row = seq_len(nrow(Y)), y = Y, mu = format(mu, digits = 15)) }))
write.table(steps, "levenberg.tsv", sep = "\t", row.names = FALSE, quote = FALSE)

# unequal_df_cap.tsv (limma 4.0.1, R 4.6.2): the prior alone where the trend's weights are bounded. Five of the
# inputs of this loop: prior weights over 7 decades, and 76-90% of the values without df.
suppressPackageStartupMessages(library(limma))
set.seed(21); meta<-NULL; id<-0
for(n in c(60,300,900)) for(fr in c(0,.5,.74,.76,.9)) for(mode in c("cov","nocov","pw","pwwide","robust")){ id<-id+1
 df<-runif(n,.5,12); df[runif(n)<fr]<-10^runif(1,-8,-3); if(id%%4==0) df[sample(n,3)]<-c(60,300,2000); cov<-rnorm(n,8,2)
 x<-exp(.2*sin(cov))*rf(n,pmax(df,1),c(4,20,1e6)[1+id%%3]); x[df<.01]<-0; if(mode=="robust") x[which(df>1)[1:3]]<-x[which(df>1)[1:3]]*30
 pw<-if(mode=="pw") runif(n,.01,1) else if(mode=="pwwide") 10^runif(n,-4,3) else NULL
 r<-fitFDistUnequalDF1(x,df,covariate=if(mode!="nocov") cov,prior.weights=pw,robust=mode=="robust"); 
 write.table(format(cbind(x,df,cov,pw=if(is.null(pw))1 else pw,scale=r$scale,df2=r$df2,shr=if(is.null(r$df2.shrunk)) NaN else r$df2.shrunk),digits=16),sprintf("/w/r_%03d_%s_%d_%g.txt",id,mode,n,fr),row.names=F,quote=F)}
