# ---- Clean text and find the most common terms ----
library(tidyverse)
library(tidytext)

tk <- read_csv("data/tickets.csv", show_col_types = FALSE)
filler <- tibble(word = c("thanks", "help", "urgent", "reply", "waiting", "still"))
words <- tk |>
  unnest_tokens(word, text) |>
  anti_join(stop_words, by = "word") |>
  anti_join(filler, by = "word")             # domain filler forms its own topic
count(words, word, sort = TRUE) |> head(10)

# ---- Topic model (LDA): discover themes without labels ----
library(topicmodels)
dtm <- words |> count(ticket_id, word) |> cast_dtm(ticket_id, word, n)
lda <- LDA(dtm, k = 4, control = list(seed = 2026))
tidy(lda, matrix = "beta") |>
  group_by(topic) |>
  slice_max(beta, n = 6) |>
  summarise(terms = paste(term, collapse = ", "))

# ---- Supervised classifier: TF-IDF + logistic regression ----
library(tidymodels)
library(textrecipes)
tk <- mutate(tk, category = factor(category))
rec <- recipe(category ~ text, data = tk) |>
  step_tokenize(text) |>
  step_tokenfilter(text, max_tokens = 300) |>
  step_tfidf(text)
wf <- workflow(rec, multinom_reg(penalty = 0.01) |> set_engine("glmnet"))
set.seed(2026)
fit_resamples(wf, vfold_cv(tk, v = 5, strata = category),
              metrics = metric_set(accuracy)) |>
  collect_metrics()         # synthetic tickets are easy; expect less on real text

# ---- LLM classification with structured output (needs an API key; not run here) ----
if (FALSE) {                # set ANTHROPIC_API_KEY, then change FALSE to TRUE
  library(ellmer)
  ticket_type <- type_object(
    category = type_enum(values = c("billing", "access", "performance", "feature")),
    urgent = type_boolean()
  )
  chat <- chat_anthropic(model = "claude-sonnet-5-5")
  classify <- function(text) chat$clone()$chat_structured(text, type = ticket_type)
  sample_tk <- slice_sample(tk, n = 50)
  sample_tk$llm <- map_chr(sample_tk$text, \(t) classify(t)$category)
  mean(sample_tk$llm == sample_tk$category)    # always check against labels
}
