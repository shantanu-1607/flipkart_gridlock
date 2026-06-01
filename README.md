# Flipkart Grid — Traffic Demand Prediction

Flipkart Grid Hackathon submission. Predicts normalized traffic demand `[0, 1]`
given geohash location, timestamp, weather conditions, and road attributes.

**Competition score = max(0, 100 × R²)**

## Results

| Metric | Score |
|---|---|
| OOF R² (all rows) | 0.9616 |
| OOF R² (day-49 only, honest proxy) | **0.9478** |
| Est. competition score | **94.78** |
| Real leaderboard | 90.62 |

## Approach

See [`approach.txt`](approach.txt) for the full write-up.

**TL;DR:**
- 89 features: geohash → lat/lon, cyclical time, peak-hour flags, one-hot categoricals, 25+ interactions, smoothed OOF target encoding (17 columns), OOF aggregation stats, spatial neighbor demand
- 2-model ensemble: LightGBM + XGBoost, `lr=0.03`, early stopping
- Trained on **full data** (day-48 + day-49) — test set is 100% day-49
- 5-fold CV (model seed 202, TE seed 42 — distinct to prevent leak credit)
- Sample weight `= 1 + 5 × demand` (6% of rows drive 77% of R²)
- Runtime: ~120s end-to-end

## Quickstart

```bash
# Create and activate the environment
python3.12 -m venv f_env
source f_env/bin/activate
pip install xgboost lightgbm scikit-learn pandas numpy

# Place competition CSVs in dataset/
# dataset/train.csv  (77,299 rows)
# dataset/test.csv   (41,778 rows)

# Run the pipeline
python run_pipeline_v3.py
# → writes submission.csv
```

## Files

| File | Purpose |
|---|---|
| `run_pipeline_v3.py` | Main pipeline — run this to generate `submission.csv` |
| `exp_features.py` | Modular feature engineering (imported by v3) |
| `traffic_pred.ipynb` | Exploratory notebook |
| `approach.txt` | Full approach write-up |
| `HANDOFF.md` | Experiment findings and handoff notes |
