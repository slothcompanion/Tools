# ---- Load and profile ----
library(tidyverse)
library(pointblank)

df <- read_csv("data/customers.csv", show_col_types = FALSE)
glimpse(df)
profile <- tibble(
  column = names(df),
  missing = map_int(df, ~ sum(is.na(.x))),
  pct_missing = round(100 * missing / nrow(df), 2),
  distinct = map_int(df, n_distinct)
)
print(profile)

# ---- Rule-based quality checks (completeness, validity, uniqueness) ----
checks <- c(
  "duplicate customer_id"  = sum(duplicated(df$customer_id)),
  "missing monthly_spend"  = sum(is.na(df$monthly_spend)),
  "negative monthly_spend" = sum(df$monthly_spend < 0, na.rm = TRUE),
  "nps outside -100..100"  = sum(!between(df$nps, -100, 100)),
  "signup in the future"   = sum(df$signup_date > Sys.Date())
)
print(checks)

# ---- Declarative schema validation (fails loudly, lists every bad row) ----
agent <- create_agent(df, label = "customers.csv") |>
  rows_distinct(columns = vars(customer_id)) |>
  col_vals_in_set(segment, set = c("Consumer", "SMB", "Enterprise")) |>
  col_vals_not_null(monthly_spend) |>
  col_vals_gte(monthly_spend, value = 0, na_pass = TRUE) |>
  col_vals_between(nps, left = -100, right = 100) |>
  col_vals_in_set(churned, set = c(0, 1)) |>
  interrogate()
agent                      # interactive report: pass/fail counts per rule
get_data_extracts(agent)   # the failing rows, step by step

# ---- Clean, and log what changed (keep an audit trail) ----
clean <- df |>
  distinct(customer_id, .keep_all = TRUE) |>
  mutate(monthly_spend = if_else(monthly_spend < 0, NA_real_, monthly_spend)) |>
  drop_na(monthly_spend)
cat(sprintf("Rows: %d -> %d (%d removed)\n",
            nrow(df), nrow(clean), nrow(df) - nrow(clean)))
write_csv(clean, "data/customers_clean.csv")
