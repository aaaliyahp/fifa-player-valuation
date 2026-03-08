# FIFA Player Market Valuation — Regression Analysis
**Aaliyah Powell | DS-310 | October 2025**

A regression analysis predicting FIFA player market values using the SoFIFA 2018–2019 dataset of 17,954 players across 92 variables.

---

## Overview
As a soccer fan, I wanted to explore what factors actually drive a player's market value. I built a multiple linear regression model using player attributes like rating, age, composure, and stamina to predict market value.

## Key Results
- **Adjusted R² = 0.91** — the model explains ~91% of variation in market value
- **RMSE ≈ €961,632** — predictions are off by ~€962K on average
- **Strongest predictors:** overall rating, potential, composure, finishing, interceptions, age
- **Surprising finding:** stamina and composure were stronger value drivers than shot power or dribbling

## Process
1. **Cleaned** 17,954 player records — renamed columns, recoded nationalities and positions
2. **Filtered** market values to €5M–€20M to reduce skew
3. **Log-transformed** market value to normalize the distribution
4. **Removed** 16 collinear predictors using a correlation matrix
5. **Split** data 80/20 into training and test sets
6. **Built** initial regression model with 20 predictors
7. **Applied** backward elimination (AIC dropped from -6149.65 to -6161.73)
8. **Validated** with residual plots and RMSE on test data

## Files
- `fifa_market_value.R` — clean, commented R script
- `project.Rmd` — full R Markdown report with visualizations and analysis

## Tools
- **R** — tidyverse, tidymodels, MASS, corrplot, ggplot2
- **Dataset:** [FIFA Players — Data.World](https://data.world/raghav333/fifa-players)
