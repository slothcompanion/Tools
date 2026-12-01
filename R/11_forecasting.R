# ---- Prepare a monthly series and hold out the last 12 months ----
library(tidyverse)
library(tsibble)
library(fable)
library(feasts)

rev <- read_csv("data/revenue_monthly.csv", show_col_types = FALSE) |>
  mutate(month = yearmonth(month)) |>
  as_tsibble(key = region, index = month)
train <- rev |> filter(month <= max(month) - 12)

# ---- Fit benchmark, ETS and ARIMA for every region at once ----
fit <- train |>
  model(SeasonalNaive = SNAIVE(revenue_k),
        ETS = ETS(revenue_k),
        ARIMA = ARIMA(revenue_k))
fc <- fit |> forecast(h = 12)

# ---- Accuracy: MASE against the seasonal naive (below 1 beats the benchmark) ----
accuracy(fc, rev) |>
  select(region, .model, MASE) |>
  pivot_wider(names_from = .model, values_from = MASE)

# ---- Refit the winning model on all data and forecast 12 months ahead ----
final <- rev |> model(ETS = ETS(revenue_k)) |> forecast(h = 12)
final |>
  hilo(80) |>
  unpack_hilo(`80%`) |>
  as_tibble() |>
  group_by(region) |>
  summarise(total = sum(.mean), lo_80 = sum(`80%_lower`), hi_80 = sum(`80%_upper`))
# Summing interval bounds is a rough guide; simulate paths for exact totals.
autoplot(final, rev |> filter(year(month) >= 2024))
