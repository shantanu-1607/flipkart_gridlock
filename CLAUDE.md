# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Flipkart Grid Hackathon — traffic demand prediction. Given a geohash location, timestamp, weather conditions, road attributes, and other features, predict `demand` (a float in [0, 1]). Competition score = `max(0, 100 × R²)`.

All active work lives in `flipkart-grid-hackathon/`. Run scripts from that directory so relative paths (`dataset/train.csv`, `submission.csv`) resolve correctly.

## Running the pipeline

```bash
cd flipkart-grid-hackathon
source f_env/bin/activate          # Python 3.12 venv
python run_pipeline_v2.py          # latest, most feature-rich version
```

`run_pipeline.py` is the earlier, leaner version (fewer features, 3-model ensemble).

Open the development notebook:
```bash
jupyter notebook traffic_pred.ipynb
```

## Script lineage

| File | Notes |
|------|-------|
| `traffic_pred_script.py` / `traffic_pred_run.py` | Identical notebook-export scripts; early prototype |
| `run_pipeline.py` | Refactored v1 — XGB + LGB + CatBoost, leak-free target encoding inside folds |
| `run_pipeline_v2.py` | v2 — adds ExtraTrees, Ridge stacking meta-learner, more features |

## Architecture

**Feature engineering** (shared across all versions):
- Geohash → lat/lon via custom base32 decoder (no external library)
- Timestamp → `tmin` (minutes since midnight), cyclical sin/cos for minute and hour, bucket slots
- Peak-hour flags: morning rush (7–10), evening rush (16–20), night (22–5)
- Categorical → binary/one-hot: `LargeVehicles`, `Landmarks`, `RoadType`, `Weather`
- Interaction features: `temp_x_hour`, `lat_x_lon`, `rush_x_lanes`, etc.
- Missing temperature imputed by geohash median, then global median; missingness indicator kept

**Target encoding (leak-free)**:
- Train: OOF smoothed target encoding — each fold's validation rows are encoded using only that fold's training rows
- Test: encoded from the full train set
- Smoothing formula: `(count × mean + m × global_mean) / (count + m)` where `m` is a per-column prior strength

**Aggregation features** (also OOF to prevent leakage): demand std, quantiles, median per geohash; per `(geohash, hour)` aggregates

**Model ensemble**:
- v1 (`run_pipeline.py`): XGBoost + LightGBM + CatBoost, grid-search optimal weights on OOF predictions
- v2 (`run_pipeline_v2.py`): same three + ExtraTrees; ensemble via Ridge stacking or weight grid, whichever OOF R² is higher

**Output**: `submission.csv` with columns `Index`, `demand`

## Dependencies

All installed in `f_env/` (Python 3.12):
- `xgboost`, `lightgbm`, `catboost`
- `scikit-learn`, `pandas`, `numpy`
- `matplotlib`, `seaborn` (notebook only)
