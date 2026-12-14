#!/usr/bin/env Rscript
## 06_fig1_plot.R -- Fig. 1 with the canonical exact-30 graph and UMAP.
##
## Panels:
##   * a: canonical UMAP, C0-C7;
##   * b: marker heatmap for C0-C5 only (C6/C7 excluded);
##   * c: Moran > 0.4 density contour;
##   * e/f: pooled fit versus the C4 ML refit in results/work_ml_c4.

suppressMessages({
  library(data.table)
  library(ggplot2)
  library(cowplot)
  library(patchwork)
  library(viridis)
  library(scales)
  library(ragg)
})

set.seed(42)
args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
script_dir <- if (length(file_arg)) {
  dirname(normalizePath(sub("^--file=", "", file_arg[[1]]), mustWork = FALSE))
} else {
  getwd()
}
PROJ <- Sys.getenv("FIG1_DIR",
                   unset = normalizePath(file.path(script_dir, ".."),
                                         mustWork = FALSE))
WORK <- file.path(PROJ, "results", "work")
TAB  <- file.path(PROJ, "results", "tables")
FIG  <- file.path(PROJ, "figures")
dir.create(FIG, recursive = TRUE, showWarnings = FALSE)

pal8 <- c("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
          "#9467bd", "#8c564b", "#e377c2", "#7f7f7f")
no_legend <- theme(legend.position = "none")
lev <- sprintf("C%d", 0:7)
panel <- fread(file.path(TAB, "fig1_marker_panel.csv"))
heat_genes <- panel$gene

rd <- function(f) fread(file.path(WORK, f))

## ---- panel a: UMAP ----
um <- rd("fig1_umap.csv")
cnt <- rd("fig1_cluster_counts.csv")
cntv <- setNames(cnt$n, cnt$cluster8)
um[, cluster := factor(cluster8, levels = lev)]

pa <- ggplot(um, aes(UMAP1, UMAP2, colour = cluster)) +
  geom_point(size = 0.15, alpha = 0.8) +
  scale_colour_manual(values = pal8,
                      labels = paste0(lev, " (n=", cntv[lev], ")"),
                      name = NULL) +
  labs(x = "UMAP1", y = "UMAP2",
       title = "NASC-seq2 fibroblasts") +
  theme_minimal(base_size = 10) +
  theme(plot.title = element_text(hjust = 0.5)) +
  guides(colour = guide_legend(override.aes = list(size = 2)))

## ---- panel b: marker heatmap (C0-C5 only) ----
long <- rd("fig1_heat_long.csv")
long[, gene := factor(gene, levels = rev(heat_genes))]
cells <- rd("fig1_heat_cells.csv")
cells[, cluster := factor(cluster8, levels = lev[1:6])]
groups <- rd("fig1_heat_groups.csv")

bar <- data.table(idx = cells$idx, cluster = cells$cluster)
centers <- bar[, .(idx = mean(idx)), by = cluster]
bounds <- groups$end[-nrow(groups)] + 0.5

p_bar <- ggplot(bar, aes(idx, 1, fill = cluster)) +
  geom_tile() +
  geom_vline(xintercept = bounds, colour = "white", linewidth = 0.4) +
  geom_text(data = centers, aes(idx, 1.9,
                                label = sub("^C", "", as.character(cluster))),
            inherit.aes = FALSE, size = 2.6, colour = "grey20", vjust = 0) +
  scale_fill_manual(values = pal8) +
  scale_x_continuous(expand = c(0, 0)) +
  coord_cartesian(ylim = c(0.5, 2.6), clip = "off") +
  theme_void() + no_legend

p_heat <- ggplot(long, aes(idx, gene, fill = value)) +
  geom_raster() +
  geom_vline(xintercept = bounds, colour = "white", linewidth = 0.4) +
  scale_fill_gradientn(colours = c("#08306b", "#21918c", "#fde725"),
                       limits = c(-2.5, 2.5), na.value = "white", name = NULL) +
  scale_x_continuous(expand = c(0, 0)) +
  labs(x = NULL, y = NULL) +
  theme_minimal(base_size = 8) +
  theme(axis.text.x = element_blank(), axis.ticks.x = element_blank(),
        panel.grid = element_blank(), legend.position = "none",
        axis.title = element_blank(), axis.text.y = element_text(size = 7))

pb <- plot_grid(p_bar, p_heat, ncol = 1, rel_heights = c(0.08, 1),
                align = "v", axis = "lr")

## ---- panels c-d ----
sc <- rd("fig1_scatter.csv")
key <- rd("fig1_key_numbers.csv")
kv <- setNames(key$value, key$metric)
df <- sc[in_scatter == TRUE]

## c: pooled ML relationship, Moran > 0.4 highlighted; red contour retained
pd <- ggplot(df, aes(x_sqrt, y_sqrt)) +
  geom_point(size = 0.01, alpha = 0.1) +
  geom_point(data = df[moran_i > 0.4], color = "red", size = 0.1) +
  geom_density_2d(data = df[moran_i > 0.4], color = "red",
                  linewidth = 0.3, bins = 7) +
  geom_point(data = df[gene == "Zfp420"], colour = "black", shape = 21,
             size = 2.2, stroke = 1, fill = NA) +
  geom_text(data = df[gene == "Zfp420"], aes(label = gene),
            nudge_x = 0.06, nudge_y = -0.11, size = 4,
            color = "#c80000", fontface = "bold") +
  geom_point(data = df[gene == "Mki67"], colour = "#c80000", shape = 21,
             size = 2.2, stroke = 1, fill = NA) +
  geom_text(data = df[gene == "Mki67"], aes(label = gene),
            nudge_x = 0.06, nudge_y = 0.11, size = 4,
            color = "#c80000", fontface = "bold") +
  labs(x = "sqrt(burst_freq_ml)", y = "sqrt(burst_size_ml)") +
  theme_minimal() + no_legend

theme_c <- theme(plot.title = element_text(hjust = 0.5, size = 8.5, face = "bold"),
                 plot.subtitle = element_text(hjust = 0, size = 8.5),
                 axis.title = element_text(size = 8.5),
                 axis.text = element_text(size = 8.5),
                 legend.position = "none")

feat <- rd("fig1_feature.csv")
moran_of <- function(g) as.numeric(kv[[paste0("moran_", g)]])
feature_panel <- function(g) {
  d <- copy(um)
  d[, value := feat[[g]][match(cell, feat$cell)]]
  ggplot(d, aes(UMAP1, UMAP2, colour = value)) +
    geom_point(size = 0.01) +
    scale_colour_gradient(low = "lightgrey", high = "blue") +
    labs(x = "UMAP_1", y = "UMAP_2", title = g,
         subtitle = sprintf("Moran's I = %.4f", moran_of(g))) +
    theme_minimal() + theme_c
}
pc <- plot_grid(feature_panel("Mki67"), feature_panel("Zfp420"), ncol = 1)

## ---- panels e-f: canonical C4 vs whole-cell ML comparison ---------------
am <- rd("fig1_comparison.csv")
summ <- rd("ml_comparison_summary.csv")

cmppanel <- function(d, xv, yv, xlab, ylab, ttl, lo = 0, cap = Inf) {
  d <- d[is.finite(get(xv)) & is.finite(get(yv)) & get(xv) > 0 & get(yv) > 0]
  rng <- range(c(d[[xv]], d[[yv]]))
  rng[1] <- max(rng[1], lo)
  rng[2] <- min(rng[2], cap)
  srow <- summ[comparison == ttl]
  de_med <- median(d[c4red == TRUE][[yv]] / d[c4red == TRUE][[xv]])
  ann <- sprintf("C4 DE: median ratio %.2f\nall genes: median ratio %.2f",
                 de_med, srow$median_ratio_cluster_over_pooled)
  ggplot(d, aes(.data[[xv]], .data[[yv]])) +
    geom_abline(slope = 1, intercept = 0, linetype = 2, colour = "grey55") +
    geom_point(colour = "grey75", size = 0.15, alpha = .55) +
    geom_point(data = d[c4red == TRUE], colour = "#d62728", size = 0.4, alpha = .85) +
    geom_point(data = d[hl == TRUE], colour = "black", shape = 21,
               size = 2.4, stroke = 1.1, fill = NA) +
    geom_label(data = d[hl == TRUE], aes(label = gene), size = 2.9,
               fontface = "bold", colour = "black", fill = "white",
               label.size = 0, label.padding = unit(.12, "lines"),
               nudge_y = ifelse(d[hl == TRUE]$gene == "Mki67", 0.28, -0.28)) +
    ## finite corner coordinates: x = -Inf becomes NA under scale_x_log10()
    ## and the annotation was silently dropped before 2026-11-18.
    annotate("text", x = rng[1], y = rng[2], hjust = -0.08, vjust = 1.2,
             label = ann, size = 2.8) +
    scale_x_log10(limits = rng) + scale_y_log10(limits = rng) +
    labs(x = xlab, y = ylab, title = ttl) +
    theme_minimal(base_size = 9) + no_legend +
    theme(plot.title = element_text(hjust = .5, size = 8.5))
}
pg <- cmppanel(am, "bf_fu", "bf_c4",
               "log(burst_freq_ml), all cells",
               "log(burst_freq_ml), C4 cells",
               "burst frequency", cap = 50)
ph <- cmppanel(am, "bs_fu", "bs_c4",
               "log(burst_size_ml), all cells",
               "log(burst_size_ml), C4 cells",
               "burst size", lo = 0.001, cap = 20)

## ---- assemble and save ----
p_row1 <- plot_grid(pa, pb, nrow = 1, rel_widths = c(1, 1.3),
                    labels = c("a", "b"))
p_row2 <- plot_grid(pd, pc, nrow = 1, labels = c("c", "d"))
p_row3 <- plot_grid(pg, ph, nrow = 1, labels = c("e", "f"))
p_fig1 <- plot_grid(p_row1, p_row2, p_row3, ncol = 1,
                    rel_heights = c(.95, 1.15, 1))

options(repr.plot.width = 12, repr.plot.height = 9.5)
ggsave(file.path(FIG, "Fig1.png"), p_fig1, width = 12, height = 9.5,
       dpi = 300, bg = "white", device = agg_png)
ggsave(file.path(FIG, "Fig1.pdf"), p_fig1, width = 12, height = 9.5,
       bg = "white", device = cairo_pdf)
cat("saved ->", file.path(FIG, "Fig1.png"), "\n")
cat("saved ->", file.path(FIG, "Fig1.pdf"), "\n")
cat(sprintf("Spearman rho = %.3f (p = %.2e, n = %d)\n",
            kv[["spearman_rho"]], kv[["spearman_p"]], kv[["spearman_n"]]))
print(summ)
