# Run: testthat::test_dir("R/tests/testthat") from the project root
mape <- function(y, yhat) {
  if (any(y == 0)) stop("MAPE undefined when y contains 0")
  100 * mean(abs((y - yhat) / y))
}

test_that("MAPE matches a known value", {
  expect_equal(mape(c(100, 200), c(110, 180)), 10)
})

test_that("MAPE rejects zeros", {
  expect_error(mape(c(0, 1), c(1, 1)))
})

test_that("clean data has unique ids and no negative spend", {
  df <- readr::read_csv("data/customers_clean.csv", show_col_types = FALSE)
  expect_false(anyDuplicated(df$customer_id) > 0)
  expect_true(all(df$monthly_spend >= 0))
})
