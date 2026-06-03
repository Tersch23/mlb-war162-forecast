# MLB WAR162 Forecast Model

Predicting a batter's next-season WAR162 (Wins Above Replacement prorated to 162 games) from prior-season performance, using a PySpark MLlib Random Forest. Built for IST 418 (Big Data Analytics) at Syracuse University.

![WAR162 Forecast research poster](war162_poster.jpg)

## Overview

Spending the most money does not guarantee winning in MLB. That disconnect motivates a focused forecasting question: how much of a hitter's next-season per-162-game value can be predicted from the season before?

The target is a rate (WAR prorated to 162 games), not a season total, so injury-shortened seasons stay comparable to full ones. Every predictor for year Y is drawn strictly from year Y-1, plus an optional rolling two-year WAR162 average. The model trains on target years 2010 to 2022 (excluding the COVID-shortened 2020) and is evaluated on a held-out 2023 season.

## Key results

- RMSE 1.454, MAE 1.143, R-squared 0.417 on the held-out 2023 test set (353 players)
- Explains roughly 42 percent of next-season variance, about double a naive prior-year baseline
- Honest forward-projection performance in line with published systems (Steamer, ZiPS, and PECOTA land in the 0.25 to 0.50 R-squared range on WAR-rate targets)

## Data leakage: what changed and why it matters

An earlier draft predicted year-Y WAR162 using year-Y features. Because several of those features are the arithmetic components of WAR, the model was effectively reconstructing the target from its own ingredients, producing an artificially high R-squared. This version removes that leakage entirely: every feature for a 2023 prediction comes strictly from 2021 and 2022 data. The resulting R-squared is lower, and that is the correct, honest outcome.

## Pipeline

1. Multi-stint aggregation. Traded players emit one row per team; these are collapsed to one row per player-season (PA-weighted averages for rate stats, sums for counting stats).
2. Lagged feature construction from the prior season (14 lagged stats plus age plus a post-2022 CBA flag).
3. Filtering (consecutive-season requirement, 100-plus PA minimum) and the train/test split.
4. Random Forest training in PySpark MLlib (100 trees, max depth 10).
5. Evaluation, feature importance, and 2023 projections.

## Tech stack

PySpark, MLlib (RandomForestRegressor), Google Colab, pandas, Baseball Reference data.

## Running it

The notebook is built for Google Colab. Open the notebook, run the setup cell to install PySpark and mount Drive, then update `WAR_PATH` in the configuration cell to point to your `war.csv` export.

## Data

The underlying `war.csv` is a pre-joined Baseball Reference export and is not committed to this repository. The notebook documents the expected schema; export comparable data from Baseball Reference to reproduce.

## Authors

Jacob VonTersch, Elijah Livingston, Schneider Joachim, Nick Robison. IST 418, Syracuse University, Spring 2026.
