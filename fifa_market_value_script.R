# ============================================================
# FIFA Player Market Valuation — DS-310 Final Project
# Author: Aaliyah Powell
# Date: October 16, 2025
# Dataset: SoFIFA.com (2018-2019 season) | 17,954 players
# ============================================================

# ── Libraries ───────────────────────────────────────────────
library(tidyverse)
library(scales)
library(janitor)
library(readr)
library(dplyr)
library(ggmosaic)
library(tidymodels)
library(caret)
library(skimr)
library(MASS)
library(corrplot)

# ── Load & Clean Data ────────────────────────────────────────
fifa_data <- read_csv("./data/fifa_cleaned.csv") %>%
  janitor::clean_names() %>%
  rename(
    international_reputation = international_reputation_1_5,
    weak_foot = weak_foot_1_5,
    skill_moves = skill_moves_1_5,
    market_value = value_euro
  )

glimpse(fifa_data)

# ── Recode Country Names ─────────────────────────────────────
fifa_data <- fifa_data %>%
  mutate(
    nationality = recode(nationality,
      "FYR Macedonia"        = "North Macedonia",
      "China PR"             = "China",
      "Korea Republic"       = "South Korea",
      "Korea DPR"            = "North Korea",
      "Central African Rep." = "Central African Republic"
    )
  )

# ── Recode Positions ─────────────────────────────────────────
fifa_data <- fifa_data %>%
  mutate(
    positions = case_when(
      str_detect(positions, "ST|CF|LW|RW|LF|RF")      ~ "Attack",
      str_detect(positions, "CAM|CM|CDM|LM|RM")        ~ "Midfield",
      str_detect(positions, "CB|LB|RB|LWB|RWB")        ~ "Defense",
      str_detect(positions, "GK")                       ~ "Goalkeeper",
      TRUE                                              ~ "Other"
    )
  )

# ── Remove Missing Values ────────────────────────────────────
fifa_data <- fifa_data %>%
  filter(!is.na(market_value)) %>%
  filter(!is.na(release_clause_euro)) %>%
  filter(!is.na(wage_euro))

# ── Filter Market Value & Log-Transform ──────────────────────
fifa_data <- fifa_data %>%
  filter(market_value > 5000000 & market_value < 20000000) %>%
  mutate(log_market_value = log(market_value))

# ============================================================
# EXPLORATORY DATA ANALYSIS
# ============================================================

# Q1: Which countries produce the highest-rated players?
highest_rated <- fifa_data %>%
  select(full_name, overall_rating, nationality) %>%
  filter(overall_rating >= 80)

highest_rated_country <- highest_rated %>%
  count(nationality, sort = TRUE) %>%
  filter(n > 10)

ggplot(data = highest_rated_country, aes(x = n, y = fct_reorder(nationality, n))) +
  geom_col(color = "gray", fill = "lightblue") +
  labs(title = "Countries That Produce The Highest Rated Football Players",
       subtitle = "Overall rating >= 80, countries with 10+ players",
       x = "Number of Players", y = NULL) +
  theme_minimal()

# Q2: What positions do the top 15 highest-rated players play?
top15 <- fifa_data %>%
  select(full_name, overall_rating, nationality, positions) %>%
  filter(overall_rating >= 80) %>%
  arrange(desc(overall_rating)) %>%
  slice(1:15)

ggplot(data = top15, aes(x = overall_rating, y = fct_reorder(full_name, overall_rating), fill = positions)) +
  geom_col() +
  labs(title = "Top 15 Highest Rated Football Players",
       y = NULL, x = "Player Rating", fill = "Position") +
  theme_minimal() +
  scale_fill_viridis_d()

# Q3: How does pay differ between positions?
total_wage_by_positions <- fifa_data %>%
  group_by(positions) %>%
  summarise(total_wage = sum(wage_euro, na.rm = TRUE))

ggplot(data = total_wage_by_positions, aes(x = total_wage, y = positions, fill = positions)) +
  geom_col() +
  scale_x_continuous(labels = scales::comma) +
  labs(title = "Total Wage (€) For Each Position",
       y = NULL, x = "Wage (€)", fill = "Position") +
  theme_minimal() +
  scale_fill_viridis_d()

# Q4: How does age affect market value?
ggplot(data = fifa_data, aes(x = age, y = market_value, color = age)) +
  geom_point(size = 2, alpha = 0.3) +
  scale_y_continuous(labels = scales::comma) +
  labs(title = "Player Market Value by Age",
       y = "Market Value (€)", x = "Age", color = "Age") +
  theme_minimal()

# Q5: How does height affect dribbling?
ggplot(data = fifa_data, aes(x = dribbling, y = height_cm)) +
  geom_point(size = 2, alpha = 0.3, color = "darkblue") +
  labs(title = "Relationship Between Player Height and Dribbling Ability",
       y = "Height (cm)", x = "Dribbling") +
  theme_minimal()

# ============================================================
# CORRELATION MATRIX (remove collinear predictors)
# ============================================================
numeric_vars <- fifa_data %>%
  select(where(is.numeric)) %>%
  select(-c(log_market_value, market_value)) %>%
  na.omit()

cor_matrix <- cor(numeric_vars)
corrplot(cor_matrix, method = "color", type = "upper",
         tl.cex = 0.6, tl.col = "black")

# ============================================================
# MODEL BUILDING
# ============================================================

# Train/Test Split (80/20)
set.seed(2005)
fifa_split <- initial_split(fifa_data, prop = 0.80)
fifa_train <- training(fifa_split)
fifa_test  <- testing(fifa_split)

# First Model
lm_1st <- lm(log_market_value ~ composure + potential + acceleration + dribbling +
               height_cm + stamina + club_rating + wage_euro + interceptions +
               finishing + age + overall_rating + weight_kgs + strength +
               heading_accuracy + reactions + shot_power + jumping + aggression + vision,
             data = fifa_train)
summary(lm_1st)

# Backward Elimination
backward_model <- stepAIC(lm_1st, direction = "backward")
summary(backward_model)

# Final Model (after backward elimination removed 8 variables)
lm_final <- lm(log_market_value ~ composure + potential + acceleration + dribbling +
                 height_cm + stamina + club_rating + wage_euro + interceptions +
                 finishing + age + overall_rating,
               data = fifa_train)
summary(lm_final)
# Adj. R² = 0.9099 | AIC = -2339.944

# Residual Plot — Training
ggplot(lm_final, aes(x = .fitted, y = .resid)) +
  geom_point(alpha = 0.4) +
  labs(title = "Residuals vs Fitted — Final Model (Training)",
       x = "Fitted", y = "Residuals") +
  theme_minimal()

# ============================================================
# TESTING THE MODEL
# ============================================================
lm_test <- lm(log_market_value ~ composure + potential + acceleration + dribbling +
                height_cm + stamina + club_rating + wage_euro + interceptions +
                finishing + age + overall_rating,
              data = fifa_test)
summary(lm_test)
# Adj. R² = 0.9179

# Residual Plot — Test
ggplot(lm_test, aes(x = .fitted, y = .resid)) +
  geom_point(alpha = 0.4) +
  labs(title = "Residuals vs Fitted — Final Model (Test)",
       x = "Fitted", y = "Residuals") +
  theme_minimal()

# ============================================================
# ROOT MEAN SQUARED ERROR (RMSE)
# ============================================================

# Training RMSE — Original Model
RMSE_train_1 <- sqrt(mean((fifa_train$market_value - exp(predict(lm_1st, fifa_train)))^2))
cat("RMSE Train (Original):", RMSE_train_1)  # ≈ €962,657

# Training RMSE — Final Model
RMSE_train_2 <- sqrt(mean((fifa_train$market_value - exp(predict(lm_final, fifa_train)))^2))
cat("RMSE Train (Final):", RMSE_train_2)      # ≈ €962,657

# Test RMSE — Original Model
RMSE_test_1 <- sqrt(mean((fifa_test$market_value - exp(predict(lm_1st, fifa_test)))^2))
cat("RMSE Test (Original):", RMSE_test_1)     # ≈ €965,465

# Test RMSE — Final Model
RMSE_test_2 <- sqrt(mean((fifa_test$market_value - exp(predict(lm_final, fifa_test)))^2))
cat("RMSE Test (Final):", RMSE_test_2)        # ≈ €961,632

# ============================================================
# SUMMARY
# Key findings:
# - Final model: Adj. R² = 0.91, RMSE ≈ €962K
# - Strongest predictors: overall_rating, potential, composure,
#   finishing, interceptions, age
# - Backward elimination removed: weight_kgs, strength,
#   heading_accuracy, reactions, shot_power, jumping,
#   aggression, vision
# ============================================================
