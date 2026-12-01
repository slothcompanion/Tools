# ---- Flow metrics from a Kanban export ----
library(tidyverse)
library(lubridate)

kb <- read_csv("data/kanban.csv", show_col_types = FALSE)
done <- kb |>
  filter(!is.na(done)) |>
  mutate(lead_time = as.numeric(done - created),
         cycle_time = as.numeric(done - started),
         flow_eff = active_days / pmax(lead_time, 1))
summary(select(done, lead_time, cycle_time, flow_eff))
done |> group_by(type) |> summarise(lead_time_p85 = quantile(lead_time, 0.85))

# ---- Weekly throughput and WIP, and a Little's Law check ----
weeks <- seq(floor_date(min(kb$created), "week", week_start = 1),
             as.Date("2026-10-12"), by = "week")
thru <- done |>
  count(week = floor_date(done, "week", week_start = 1)) |>
  complete(week = seq(min(week), max(week), by = "week"), fill = list(n = 0))
wip <- map_int(weeks, \(w) sum(kb$started <= w & (is.na(kb$done) | kb$done > w)))
cat(sprintf(paste("Avg WIP %.1f, avg throughput %.1f/week ->",
                  "Little's Law cycle time %.1f days (observed %.1f)\n"),
            mean(wip), mean(thru$n), 7 * mean(wip) / mean(thru$n),
            mean(done$cycle_time)))

# ---- Monte Carlo forecast: when will the next 30 items be done? ----
set.seed(2026)
hist <- tail(thru$n, 12)                      # last 12 weeks of throughput
weeks_needed <- replicate(10000, {
  total <- 0; w <- 0
  while (total < 30) { total <- total + sample(hist, 1); w <- w + 1 }
  w
})
quantile(weeks_needed, c(0.5, 0.85, 0.95))
