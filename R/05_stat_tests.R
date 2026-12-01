# ---- Setup ----
library(tidyverse)
cust <- read_csv("data/customers_clean.csv", show_col_types = FALSE)
ab <- read_csv("data/ab_test.csv", show_col_types = FALSE)

# ---- Continuous outcome: 2 groups, 3+ groups, paired ----
two <- filter(cust, channel %in% c("Web", "Sales"))
t.test(nps ~ channel, data = two)                 # Welch by default
wilcox.test(nps ~ channel, data = two)            # rank-sum
summary(aov(nps ~ region, data = cust))
kruskal.test(nps ~ region, data = cust)
set.seed(1); before <- rnorm(50, 42, 4); after <- before - 1.5
t.test(before, after, paired = TRUE)
wilcox.test(before, after, paired = TRUE)

# ---- Categorical and proportions ----
chisq.test(table(cust$segment, cust$churned))
fisher.test(table(cust$treatment, cust$churned))
conv <- ab |> group_by(variant) |> summarise(x = sum(converted), n = n())
prop.test(conv$x, conv$n)

# ---- Correlation ----
cor.test(cust$support_tickets, cust$nps)                     # Pearson
cor.test(cust$support_tickets, cust$nps, method = "spearman", exact = FALSE)

# ---- Regression family: linear, robust/quantile, logistic, count ----
coef(lm(nps ~ support_tickets + tenure_months, data = cust))
round(coef(quantreg::rq(monthly_spend ~ support_tickets + segment,
                        tau = 0.5, data = cust)), 2)
logit <- glm(churned ~ tenure_months + support_tickets + nps,
             family = binomial, data = cust)
broom::tidy(logit, exponentiate = TRUE, conf.int = TRUE)   # odds ratios
pois <- glm(support_tickets ~ segment, family = poisson, data = cust)
nb <- MASS::glm.nb(support_tickets ~ segment, data = cust)
c(poisson_aic = AIC(pois), negbin_aic = AIC(nb))

# ---- Nested data: mixed-effects model and GEE (customers within regions) ----
# Region variance is near zero in this data (a "singular fit" note is expected),
# which tells you a plain regression would do. Keep the model when groups differ.
mixed <- lme4::lmer(nps ~ support_tickets + (1 | region), data = cust)
summary(mixed)$coefficients
gee <- geepack::geeglm(churned ~ support_tickets, id = factor(region),
                       family = binomial, corstr = "exchangeable",
                       data = arrange(cust, region))
broom::tidy(gee)

# ---- Many comparisons: adjust p-values ----
round(p.adjust(c(0.01, 0.04, 0.03, 0.20), method = "holm"), 3)
