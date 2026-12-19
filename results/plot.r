# Plot the scalability experiment: number of LiftedCI calls vs. domain size N,
# for the lifted histogram search (Algorithm 1), its binary-search
# variant (single action value), and the ground baseline, one panel per number m
# of action values.
#
# Usage: Rscript results/plot.r
# Produces results/scalability.pdf

library(ggplot2)

df <- read.csv(file.path("results", "aggregated.csv"), stringsAsFactors = FALSE)

# Nicer method labels and a stable ordering / colour mapping.
labels <- c(
  ground        = "Ground (action-set search)",
  lifted_linear = "Lifted (histogram search, Alg. 1)",
  lifted_binary = "Lifted (binary search)"
)
df$method <- factor(labels[df$method], levels = labels)
df$m <- factor(paste0("m = ", df$m))

p <- ggplot(df, aes(x = N, y = mean_ncalls, colour = method, shape = method)) +
  geom_line() +
  geom_point(size = 2) +
  scale_y_log10() +
  facet_wrap(~ m) +
  labs(
    x = "domain size N (number of candidate individuals)",
    y = "mean number of LiftedCI calls (log scale)",
    colour = NULL, shape = NULL
  ) +
  theme_bw() +
  theme(legend.position = "top")

ggsave(file.path("results", "scalability.pdf"), plot = p, width = 8, height = 4)
cat("Wrote results/scalability.pdf\n")
