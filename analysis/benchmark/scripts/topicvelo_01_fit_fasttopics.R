#!/usr/bin/env Rscript
# TopicVelo step 1: official FastTopics topic model + differential expression.
#
# Mirrors the TopicVelo tutorial R markdown (tutorial/scNTseq_FastTopics.Rmd):
#   fit_topic_model(S_U_counts, k = K)
#   de_analysis(fit, S_U_counts)
#   save L, F, postmean, lfsr, z
#
# Input  (external/topicvelo/cache/<ds>/):
#   <ds>_SU_counts.mtx   cells x 2G raw counts [spliced | unspliced]
#   <ds>_words.csv       word names, one per column
# Output (same directory):
#   <ds>_fasttopics_k<K>.rds          fitted model
#   <ds>_fasttopics_de_k<K>.rds       DE result
#   <ds>_L.csv, <ds>_F.csv, <ds>_de_postmean.csv,
#   <ds>_de_lfsr.csv, <ds>_de_z.csv, <ds>_model_words.csv
#   <ds>_fasttopics_meta.json
#
# K defaults to 8, the topic number selected in the TopicVelo tutorial.
# Run with R_LIBS_USER pointing at the isolated fastTopics 0.7.38 library.

suppressPackageStartupMessages({
  library(Matrix)
  library(fastTopics)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("usage: topicvelo_01_fit_fasttopics.R <dataset> [K]")
ds <- args[1]
K <- if (length(args) >= 2) as.integer(args[2]) else 8L
here <- tryCatch(dirname(normalizePath(sub("^--file=", "",
           grep("^--file=", commandArgs(FALSE), value = TRUE)))),
           error = function(e) getwd())
cache <- file.path(here, "..", "external", "topicvelo", "cache", ds)
cache <- normalizePath(cache, mustWork = TRUE)
seed <- 111L

t0 <- Sys.time()
X <- as(Matrix::readMM(file.path(cache, paste0(ds, "_SU_counts.mtx"))),
        "CsparseMatrix")
words <- read.csv(file.path(cache, paste0(ds, "_words.csv")),
                  stringsAsFactors = FALSE)$word
stopifnot(ncol(X) == length(words))
cat(sprintf("[%s] read %d x %d counts, nnz=%d\n",
            ds, nrow(X), ncol(X), length(X@x)))

nz <- Matrix::colSums(X) > 0
cat(sprintf("[%s] all-zero words removed: %d\n", ds, sum(!nz)))
X <- X[, nz, drop = FALSE]
model_words <- words[nz]
cat(sprintf("[%s] topic model input: %d cells x %d words, K=%d\n",
            ds, nrow(X), ncol(X), K))

set.seed(seed)
fit <- fit_topic_model(X, k = K)
t_fit <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
cat(sprintf("[%s] fit_topic_model done in %.1f s\n", ds, t_fit))

de <- de_analysis(fit, X)
t_de <- as.numeric(difftime(Sys.time(), t0, units = "secs")) - t_fit
cat(sprintf("[%s] de_analysis done in %.1f s\n", ds, t_de))

saveRDS(fit, file.path(cache, paste0(ds, "_fasttopics_k", K, ".rds")))
saveRDS(de, file.path(cache, paste0(ds, "_fasttopics_de_k", K, ".rds")))
write.csv(fit$L, file.path(cache, paste0(ds, "_L.csv")), row.names = FALSE)
write.csv(fit$F, file.path(cache, paste0(ds, "_F.csv")), row.names = FALSE)
write.csv(de$postmean, file.path(cache, paste0(ds, "_de_postmean.csv")),
          row.names = FALSE)
write.csv(de$lfsr, file.path(cache, paste0(ds, "_de_lfsr.csv")),
          row.names = FALSE)
write.csv(de$z, file.path(cache, paste0(ds, "_de_z.csv")), row.names = FALSE)
write.csv(data.frame(word = model_words),
          file.path(cache, paste0(ds, "_model_words.csv")), row.names = FALSE)

meta <- sprintf(paste0(
  "{\n  \"dataset\": \"%s\",\n  \"K\": %d,\n  \"seed\": %d,\n",
  "  \"n_cells\": %d,\n  \"n_words\": %d,\n  \"n_words_all_zero_removed\": %d,\n",
  "  \"fit_s\": %.1f,\n  \"de_s\": %.1f,\n",
  "  \"fastTopics_version\": \"%s\",\n",
  "  \"call\": \"fit_topic_model(X, k=%d); de_analysis(fit, X)\"\n}\n"),
  ds, K, seed, nrow(X), ncol(X), sum(!nz), t_fit, t_de,
  as.character(packageVersion("fastTopics")), K)
writeLines(meta, file.path(cache, paste0(ds, "_fasttopics_meta.json")))
cat(sprintf("[%s] wrote FastTopics outputs to %s\n", ds, cache))
