# Alabama Crimson Tide 4th-Down Conversion Prediction (2018–2025)

A supervised machine learning project analyzing whether situational game factors can predict the outcome (Success vs. Stop) of an Alabama football fourth-down conversion attempt.

## Overview
- **Dataset:** 218 complete fourth-down conversion attempts across 8 seasons (2018–2025), sourced from CollegeFootballData (`cfbfastR`) with 0% missing values.
- **Target Variable:** `conversion_success` (`1` = Converted / Touchdown / Automatic First Down, `0` = Stopped / Turnover)
- **Predictor Variables (8):** Distance (Yards), Yards to Goal, Score Differential, Period (Quarter), Clock Minutes, Play Type (Run vs. Pass), Home/Away, Conference Opponent (Power 5 vs. Non-P5)
- **Split:** 174 training plays / 44 held-out test plays (`StandardScaler` fit on training set only for distance-based modeling)

## Models & Results (Held-Out Test Set, n = 44)

| Model | Test Accuracy | MAE | Notes |
|---|---|---|---|
| **Baseline (Majority Class)** | 56.82% | 0.4318 | Always predicts conversion |
| **Decision Tree** (`max_depth=3`, entropy) | 59.09% | 0.4091 | Top drivers: Yards to Goal (0.5393), Distance (0.3286), Clock Minutes (0.1321) |
| **K-Nearest Neighbors** (`k=5`, Euclidean, uniform weights) | **75.00%** | **0.2500** | Tuned across odd `k=1` to `15`; beat baseline by +18.18 pp |

## Key Takeaway
K-NN outperformed the Decision Tree by 15.91 percentage points on test accuracy. In football, fourth-down conversions rarely come down to a single rigid yardage cutoff—comparing the full combination of situational features against similar historical plays captured game context better than shallow split rules.

## Files Included
- `model_4th_down.py` — Full Python script (`pandas`, `scikit-learn`, `matplotlib`)
- `Alabama_4th_Down_Project_Dataset.xlsx` — Audited dataset (218 observations, 0% missing values)
- Figures — Decision Tree visual and K-NN evaluation outputs
- Full project report

## Data Prep Note
Raw play-by-play records were sourced from CollegeFootballData, formatted into Excel with AI assistance, and manually audited and cross-referenced for accuracy before modeling in Python.
