# Reference for tests/test_hashing.py::test_clara_swaps_ties_and_numbers_are_rs, made with
# R 4.6.1, cluster 2.1.8.3 (run as a black box: inputs in, clusterings out):
#   Rscript make_clara_ties.R   (in this folder)
# clara_ties_points.tsv: small data sets on which clara's swap phase (pamLike = FALSE) differs
# from PAM's, with many equal distances (tie rules, cluster numbers, duplicate medoids).
library(cluster)
d <- read.delim("clara_ties_points.tsv", stringsAsFactors = FALSE)
d$clustering <- sapply(seq_len(nrow(d)), function(i) {
  x <- do.call(rbind, lapply(strsplit(strsplit(d$x[i], ";")[[1]], ","), as.numeric))
  paste(clara(x, d$k[i], samples = d$samples[i], sampsize = d$sampsize[i])$clustering, collapse = " ")
})
write.table(d[, c("case", "clustering")], "clara_ties_reference.tsv", sep = "\t", row.names = FALSE, quote = FALSE)
