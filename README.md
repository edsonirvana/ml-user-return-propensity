# 🔁 user-return-propensity

> Predict the likelihood of a user returning to a specific venue, location, or place — built and validated at production scale across millions of user-place pairs.

Unlike churn models that focus on the supplier side (will this merchant stop operating?), this model focuses on the **demand side**: given that a user has already visited a place, what is the probability they will return?

---

## Why this exists

Transactional businesses — ticketing platforms, food & beverage venues, loyalty programs, marketplaces — accumulate massive interaction histories between users and locations. Most of this signal goes unused beyond basic recency filters.

This pipeline was built to answer: **can we score every user-place pair with a return probability, using only behavioral history?**

The answer is yes — and the resulting scores can feed retention campaigns, personalized recommendations, capacity planning, and engagement prioritization.

---

## What it solves

| Problem | How this pipeline addresses it |
|---|---|
| No structured return label | Label is derived from future transaction activity within a configurable time window |
| Millions of user-place pairs | Data loaded in 3-month batches from source to avoid memory overflow |
| Users behave differently across places | RFM features are computed per user-place pair, not globally |
| Categorical features (gender, seasonality) | CatBoostClassifier handles them natively — no encoding required |
| Class imbalance | Balanced class weights computed automatically before training |
| Model reuse at inference | Model loaded from MLflow registry — same artifact trained once, scored continuously |

---

## Use cases

- **Food & beverage venues** — score which past visitors are most likely to return this weekend
- **Ticketing / events** — identify high-propensity users for targeted presale campaigns
- **Loyalty programs** — predict dormancy before it happens and trigger re-engagement
- **Marketplaces** — rank returning buyer likelihood per seller for CRM prioritization
- **Subscription commerce** — score which churned users are most likely to reactivate

---

## Feature engineering

Features are computed per `(user_id, place_id)` pair across a configurable 12-month window.

### 1. Interval features
Statistics of the time (in days) between consecutive visits to the same place:
- `interval_days_mean` — average days between visits
- `interval_days_std` — variability in visit cadence (0 if only one visit)
- `interval_days_min` — shortest gap between visits
- `interval_days_max` — longest gap between visits

### 2. Seasonality features
When the user first and last visited this place:
- `month_first_purchase` — month of the user's first visit (categorical)
- `quarter_first_purchase` — quarter of first visit (categorical)
- `month_last_purchase` — month of the most recent visit (categorical)
- `quarter_last_purchase` — quarter of most recent visit (categorical)

### 3. Quantity features
How diversified is the user across all places?
- `count_places_visited` — number of distinct places the user visited in the window

### 4. Per-pair RFM features
Recency, Frequency, and Monetary value for this specific user at this specific place:
- `recency` — days since last visit, relative to the place's most recent transaction date
- `frequency_count` — number of distinct visits (events) at this place
- `average_mean_ticket` — mean transaction value at this place

### 5. User-level RFM aggregations
The user's overall behavior profile across all places they visited:
- `user_average_mean_ticket_min/max/mean/median`
- `user_frequency_min/max/mean/median`
- `user_recency_min/max/mean/median`

### 6. User info features
- `age` — clipped to valid range (0–120)
- `gender` — categorical, filled with "Other" when missing

---

## Model

**Algorithm:** CatBoostClassifier
**Categorical features:** gender, month/quarter of first and last purchase (passed natively)
**Class weighting:** balanced weights computed from training distribution
**Threshold:** 0.70 (configurable — higher than standard 0.50 for precision-focused scoring)
**Validation:** train/test split (80/20)
**Sample size:** 1M rows per training run (configurable)

### Key decisions and why

**Threshold at 0.70**
This model feeds marketing and retention campaigns. A false positive (predicting return for someone who won't) wastes campaign spend. Keeping the threshold high produces fewer, higher-confidence signals — preferable when precision matters more than recall.

**RFM computed per pair, not globally**
A user who visits 20 places and buys once at each is behaviorally different from one who visits 3 places and buys 20 times at one of them. Global RFM loses this nuance. Per-pair RFM preserves it.

**User-level RFM as context**
Knowing that a user has high frequency across all their places (not just this one) adds a behavioral profile signal — frequent users in general are more likely to return anywhere.

**Data loaded in 3-month batches**
Production datasets with millions of user-place interactions cannot be loaded in a single query without timeout or memory issues. The pipeline batches Snowflake reads quarterly and caches results before processing.

---

## Tunable parameters

```python
WINDOW_SIZE = 12          # Months of history to use for feature generation
MODEL_THRESHOLD = 0.70    # Probability threshold for positive classification
SAMPLE_SIZE = 1_000_000   # Max training rows per run
TEST_SIZE = 0.2           # Train/test split ratio
```

---

## Input schema

```
user_id           string    Unique user identifier
place_id          string    Unique place/venue identifier
transaction_date  date      Date of each transaction
total_value       float     Transaction amount
event_id          string    Unique event/visit identifier
age               int       User age (optional)
gender            string    User gender (optional)
```

---

## Output schema

```
user_id       string    User identifier
place_id      string    Place identifier
probability   float     Return probability score (0.0 – 1.0)
```

---

## Quick start

```python
import pandas as pd
from src.features import generate_all_features
from src.training import train_propensity_model
from src.predict import predict_return_propensity

# 1. Load transactions
transactions = pd.read_csv("transactions.csv", parse_dates=["transaction_date"])

# 2. Generate features (12-month window)
features = generate_all_features(transactions, window_months=12)

# 3. Train (if you have return labels)
model = train_propensity_model(features, target_col="returned")

# 4. Score all user-place pairs
scores = predict_return_propensity(model, features)
```

---

## Project structure

```
user-return-propensity/
├── README.md
├── requirements.txt
├── src/
│   ├── features.py        ← Feature engineering (interval, seasonality, RFM, user info)
│   ├── training.py        ← CatBoost training with class weights
│   ├── predict.py         ← Inference pipeline (loads from MLflow registry)
│   └── utils.py           ← Shared helpers
├── examples/
│   ├── example_usage.py   ← End-to-end with synthetic data
│   └── sample_data.csv    ← Input schema reference
└── docs/
    ├── feature_dictionary.md
    └── tuning_guide.md
```

---

## Production-validated insights

- **Interval regularity is the strongest signal** — users with consistent, predictable visit cadence have far higher return rates than irregular visitors with similar recency
- **Quarter of last purchase matters** — users whose last visit was in a high-season quarter show different return patterns even with identical recency
- **User diversity (count_places_visited) is inversely correlated with per-place return** — highly exploratory users are less likely to return to any single place
- **Threshold at 0.70 reduced campaign waste significantly** — lower thresholds generated volume but poor conversion; 0.70 produced higher-quality leads at lower reach

---

## Requirements

```
catboost>=1.2
scikit-learn>=1.3
pandas>=2.0
numpy>=1.26
mlflow>=2.9
```

---

## License

MIT
