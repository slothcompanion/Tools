# ---- KPI summary by segment ----
library(tidyverse)

cust <- read_csv("data/customers_clean.csv", show_col_types = FALSE)
kpis <- cust |>
  group_by(segment) |>
  summarise(customers = n(),
            avg_spend = mean(monthly_spend),
            median_spend = median(monthly_spend),
            churn_rate = mean(churned),
            avg_nps = mean(nps)) |>
  arrange(desc(avg_spend))
print(kpis)

# ---- Period-over-period growth and CAGR ----
rev <- read_csv("data/revenue_monthly.csv", show_col_types = FALSE)
total <- rev |>
  group_by(month) |>
  summarise(revenue_k = sum(revenue_k)) |>
  mutate(yoy_pct = 100 * (revenue_k / lag(revenue_k, 12) - 1),
         rolling_3m = slider::slide_dbl(revenue_k, mean, .before = 2,
                                        .complete = TRUE))
years <- as.numeric(diff(range(total$month))) / 365.25
cagr <- (last(total$revenue_k) / first(total$revenue_k))^(1 / years) - 1
print(tail(total, 3))
cat(sprintf("CAGR: %.1f%%\n", 100 * cagr))

# ---- Trend chart with one message in the title ----
p <- ggplot(rev, aes(month, revenue_k, colour = region)) +
  geom_line(linewidth = 0.6) +
  labs(title = "West leads revenue; all regions grow about 6% a year",
       x = NULL, y = "Revenue ($k)", colour = NULL) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "top")
ggsave("output/revenue_trend_r.png", p, width = 8, height = 4, dpi = 150)
