# Reproducible R pipeline: run with targets::tar_make(); view with tar_visnetwork()
library(targets)
tar_option_set(packages = c("tidyverse"))

list(
  tar_target(raw_file, "data/customers.csv", format = "file"),
  tar_target(raw, readr::read_csv(raw_file, show_col_types = FALSE)),
  tar_target(clean, raw |>
               dplyr::distinct(customer_id, .keep_all = TRUE) |>
               dplyr::filter(!is.na(monthly_spend), monthly_spend >= 0)),
  tar_target(model, glm(churned ~ tenure_months + support_tickets + nps,
                        family = binomial, data = clean)),
  tar_target(kpis, clean |>
               dplyr::group_by(segment) |>
               dplyr::summarise(churn_rate = mean(churned), n = dplyr::n()))
)
