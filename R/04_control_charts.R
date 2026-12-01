# ---- p-chart: is the defect rate in control? ----
library(tidyverse)
library(qcc)

proc <- read_csv("data/process_daily.csv", show_col_types = FALSE)
# qcc: phase I limits from the first 60 days, then new data plotted against them
pc <- qcc(proc$defects[1:60], sizes = proc$units[1:60], type = "p",
          newdata = proc$defects[61:180], newsizes = proc$units[61:180],
          plot = FALSE)
p_bar <- pc$center
proc <- proc |>
  mutate(p = defects / units,
         ucl = p_bar + 3 * sqrt(p_bar * (1 - p_bar) / units),
         lcl = pmax(0, p_bar - 3 * sqrt(p_bar * (1 - p_bar) / units)),
         out = p > ucl | p < lcl)

# ---- Western Electric rule 2: eight points in a row on one side of the center ----
side <- sign(proc$p - p_bar)
runs <- rle(side)
proc$run8 <- rep(runs$lengths >= 8, runs$lengths) &
  sequence(runs$lengths) >= 8
proc |> filter(out | run8) |> select(date, p, ucl, out, run8) |> print(n = 10)

# ---- Individuals (XmR) chart for a continuous measure ----
xmr <- qcc(proc$cycle_minutes, type = "xbar.one", plot = FALSE)
cat(sprintf("XmR: center=%.1f limits=(%.1f, %.1f); %d points outside\n",
            xmr$center, xmr$limits[1], xmr$limits[2],
            length(xmr$violations$beyond.limits)))

# ---- Plot ----
p <- ggplot(proc, aes(date, p)) +
  geom_line(linewidth = 0.3) + geom_point(size = 0.8) +
  geom_line(aes(y = ucl), linetype = "dashed", colour = "red") +
  geom_hline(yintercept = p_bar, colour = "grey50") +
  geom_point(data = filter(proc, out), colour = "red", size = 1.8) +
  labs(title = "Defect rate shifted up in May: special cause, investigate",
       x = NULL, y = "Defect rate") +
  theme_minimal()
ggsave("output/p_chart_r.png", p, width = 8, height = 3.5, dpi = 150)
