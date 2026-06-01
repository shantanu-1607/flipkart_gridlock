"""
run_pipeline_v3.py — clean, fast, reproducible training pipeline.

4-model ensemble: LightGBM + XGBoost + CatBoost + ExtraTrees.
Seed ensemble: 2 CV seeds averaged to reduce prediction variance.
Equal blend weights: conservative generalisation over the 4 models.
Multi-radius spatial neighbor features (k=3, k=5, k=10).
Full-data training (day-48 + day-49); sample weight 1 + 5*demand.

Run:
    cd flipkart-grid-hackathon
    source f_env/bin/activate
    python run_pipeline_v3.py
"""
from __future__ import annotations

import time
import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree
from sklearn.ensemble import ExtraTreesRegressor
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb

import exp_features as F

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("v3")

MODELS = ["lgb", "xgb", "cb", "et"]


# ── Config ────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Config:
    train_path: str = "dataset/train.csv"
    test_path: str = "dataset/test.csv"
    out_path: str = "submission.csv"

    seed_te: int = 42          # target-encoding OOF seed (fixed)
    cv_seeds: tuple = (202, 777)  # seed ensemble — averaged for variance reduction
    n_folds: int = 5
    sw_strength: float = 5.0   # sample weight = 1 + sw_strength * demand

    lr: float = 0.03
    max_estimators: int = 4000
    es_rounds: int = 100

    pred_clip_lo: float = 1e-7
    pred_clip_hi: float = 1.0


CFG = Config()

REQUIRED_TRAIN_COLS = [
    "geohash", "day", "timestamp", "demand", "RoadType", "NumberofLanes",
    "LargeVehicles", "Landmarks", "Temperature", "Weather",
]
REQUIRED_TEST_COLS = [c for c in REQUIRED_TRAIN_COLS if c != "demand"] + ["Index"]


# ── Data loading & validation ─────────────────────────────────────────────────
def load_data(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(cfg.train_path)
    test = pd.read_csv(cfg.test_path)

    missing_tr = set(REQUIRED_TRAIN_COLS) - set(train.columns)
    missing_te = set(REQUIRED_TEST_COLS) - set(test.columns)
    if missing_tr:
        raise ValueError(f"train.csv missing columns: {sorted(missing_tr)}")
    if missing_te:
        raise ValueError(f"test.csv missing columns: {sorted(missing_te)}")
    if len(train) == 0 or len(test) == 0:
        raise ValueError("train or test is empty")
    if train["demand"].isna().any():
        raise ValueError("train.demand contains NaN")
    if not train["demand"].between(0, 1).all():
        raise ValueError("train.demand has values outside [0, 1]")

    log.info("Loaded  train=%s  test=%s  (day counts: %s)",
             train.shape, test.shape, train["day"].value_counts().to_dict())
    return train, test


# ── Feature engineering ───────────────────────────────────────────────────────
def _add_neighbor_radius(train: pd.DataFrame, test: pd.DataFrame,
                         gh_lat: dict, gh_lon: dict,
                         k: int, cfg: Config) -> str:
    """OOF spatial neighbor mean demand at radius k."""
    unique_ghs = list(gh_lat.keys())
    coords = np.radians([[gh_lat[g], gh_lon[g]] for g in unique_ghs])
    tree = BallTree(coords, metric="haversine")
    _, idx_mat = tree.query(coords, k=k + 1)  # +1 includes self; drop index 0

    feat = f"neighbor_k{k}"
    kf_te = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed_te)
    glob_mean = train["demand"].mean()

    oof = np.zeros(len(train))
    for ti, vi in kf_te.split(train):
        gh_mean = train.iloc[ti].groupby("geohash")["demand"].mean().to_dict()
        nmean = {
            gh: np.mean([gh_mean.get(unique_ghs[j], glob_mean) for j in idx_mat[i, 1:]])
            for i, gh in enumerate(unique_ghs)
        }
        oof[vi] = train.iloc[vi]["geohash"].map(nmean).fillna(glob_mean).values
    train[feat] = oof

    gh_mean_full = train.groupby("geohash")["demand"].mean().to_dict()
    nmean_full = {
        gh: np.mean([gh_mean_full.get(unique_ghs[j], glob_mean) for j in idx_mat[i, 1:]])
        for i, gh in enumerate(unique_ghs)
    }
    test[feat] = test["geohash"].map(nmean_full).fillna(glob_mean)
    return feat


def build_features(train: pd.DataFrame, test: pd.DataFrame, cfg: Config):
    """Returns (train, test, feature_list) — all OOF-safe, no NaN/inf."""
    train, test, gh_lat, gh_lon, road_cols, weather_cols = F.add_static_features(
        train.copy(), test.copy())
    train, test, added = F.add_target_features(
        train, test, gh_lat, gh_lon, seed=cfg.seed_te,
        include_extremes=True, neighbor_oof=True)  # includes neighbor_demand (k=5)

    for k in (3, 10):
        added.append(_add_neighbor_radius(train, test, gh_lat, gh_lon, k, cfg))

    feats: list[str] = []
    seen: set[str] = set()
    for f in list(F.BASE_FEATURES) + road_cols + weather_cols + added:
        if f not in seen:
            seen.add(f)
            feats.append(f)

    std_cols = [f for f in feats if f.endswith("_std")]
    for df in (train, test):
        df[std_cols] = df[std_cols].fillna(0.0)

    assert feats, "empty feature list"
    miss = [f for f in feats if f not in test.columns]
    assert not miss, f"features absent from test: {miss[:5]}"
    if not np.isfinite(train[feats].to_numpy(dtype=np.float64)).all():
        raise ValueError("non-finite values in train feature matrix")
    if not np.isfinite(test[feats].to_numpy(dtype=np.float64)).all():
        raise ValueError("non-finite values in test feature matrix")

    log.info("Built features: %d columns", len(feats))
    return train, test, feats


# ── Models ────────────────────────────────────────────────────────────────────
def make_lgb(cfg: Config) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=cfg.max_estimators, learning_rate=cfg.lr,
        max_depth=8, num_leaves=127, min_child_samples=50,
        subsample=0.75, colsample_bytree=0.55,
        reg_alpha=1.0, reg_lambda=3.0,
        random_state=None, n_jobs=-1, verbose=-1)  # seed set per-run below


def make_xgb(cfg: Config) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=cfg.max_estimators, learning_rate=cfg.lr,
        max_depth=7, min_child_weight=8,
        subsample=0.75, colsample_bytree=0.55, colsample_bylevel=0.7,
        reg_alpha=1.0, reg_lambda=3.0, gamma=0.1,
        random_state=None, n_jobs=-1,
        early_stopping_rounds=cfg.es_rounds, eval_metric="rmse")


def make_cb(cfg: Config) -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=cfg.max_estimators, learning_rate=cfg.lr,
        depth=8, l2_leaf_reg=3.0,
        subsample=0.75, random_seed=None, verbose=0,
        early_stopping_rounds=cfg.es_rounds)


def make_et(cfg: Config) -> ExtraTreesRegressor:
    return ExtraTreesRegressor(
        n_estimators=500, max_depth=20, min_samples_leaf=5,
        max_features=0.6, random_state=None, n_jobs=-1)


def _clip(cfg: Config, a: np.ndarray) -> np.ndarray:
    return np.clip(a, cfg.pred_clip_lo, cfg.pred_clip_hi)


# ── 5-fold CV × seed ensemble ─────────────────────────────────────────────────
def train_cv(train: pd.DataFrame, test: pd.DataFrame, feats: list[str], cfg: Config):
    """5-fold KFold over the full training set, averaged across cv_seeds.
    Returns OOF arrays (seed-averaged) and averaged test predictions."""
    X, y = train[feats], train["demand"].to_numpy()
    Xte = test[feats]
    sw = (1.0 + cfg.sw_strength * y).astype(np.float32)

    n_tr, n_te = len(train), len(test)
    n_seeds = len(cfg.cv_seeds)
    oof = {m: np.zeros(n_tr) for m in MODELS}
    test_pred = {m: np.zeros(n_te) for m in MODELS}
    y_clip = _clip(cfg, y)

    for s_idx, seed in enumerate(cfg.cv_seeds):
        log.info("── seed %d  (%d/%d) ──────────────────────────────────────", seed, s_idx + 1, n_seeds)
        oof_seed = {m: np.zeros(n_tr) for m in MODELS}
        kf = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=seed)

        for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
            t0 = time.time()
            Xtr, Xval = X.iloc[tr_idx], X.iloc[val_idx]
            ytr, yval = y[tr_idx], y[val_idx]
            swtr = sw[tr_idx]

            try:
                m_lgb = make_lgb(cfg)
                m_lgb.set_params(random_state=seed)
                m_lgb.fit(Xtr, ytr, sample_weight=swtr, eval_set=[(Xval, yval)],
                          callbacks=[lgb.early_stopping(cfg.es_rounds), lgb.log_evaluation(0)])
                oof_seed["lgb"][val_idx] = m_lgb.predict(Xval)
                test_pred["lgb"] += m_lgb.predict(Xte) / (cfg.n_folds * n_seeds)

                m_xgb = make_xgb(cfg)
                m_xgb.set_params(random_state=seed)
                m_xgb.fit(Xtr, ytr, sample_weight=swtr, eval_set=[(Xval, yval)], verbose=False)
                oof_seed["xgb"][val_idx] = m_xgb.predict(Xval)
                test_pred["xgb"] += m_xgb.predict(Xte) / (cfg.n_folds * n_seeds)

                m_cb = make_cb(cfg)
                m_cb.set_params(random_seed=seed)
                m_cb.fit(Xtr, ytr, sample_weight=swtr, eval_set=(Xval, yval))
                oof_seed["cb"][val_idx] = m_cb.predict(Xval)
                test_pred["cb"] += m_cb.predict(Xte) / (cfg.n_folds * n_seeds)

                m_et = make_et(cfg)
                m_et.set_params(random_state=seed)
                m_et.fit(Xtr, ytr, sample_weight=swtr)
                oof_seed["et"][val_idx] = m_et.predict(Xval)
                test_pred["et"] += m_et.predict(Xte) / (cfg.n_folds * n_seeds)

            except Exception as e:
                raise RuntimeError(f"seed {seed} fold {fold} failed: {e}") from e

            scores = {m: r2_score(y_clip[val_idx], _clip(cfg, oof_seed[m][val_idx])) for m in MODELS}
            log.info("  fold %d  LGB=%.4f  XGB=%.4f  CB=%.4f  ET=%.4f  (%.1fs)",
                     fold, scores["lgb"], scores["xgb"], scores["cb"], scores["et"],
                     time.time() - t0)

        # accumulate OOF (average across seeds)
        for m in MODELS:
            oof[m] += oof_seed[m] / n_seeds

        d49 = (train["day"] == 49).values
        seed_scores = {m: r2_score(y_clip[d49], _clip(cfg, oof_seed[m][d49])) for m in MODELS}
        log.info("  seed %d day-49  LGB=%.4f  XGB=%.4f  CB=%.4f  ET=%.4f",
                 seed, seed_scores["lgb"], seed_scores["xgb"], seed_scores["cb"], seed_scores["et"])

    return oof, test_pred


# ── Equal-weight blend ────────────────────────────────────────────────────────
def _ensemble(preds: dict, cfg: Config) -> np.ndarray:
    """Equal-weight mean across all 4 models — conservative and robust."""
    return _clip(cfg, sum(_clip(cfg, preds[m]) for m in MODELS) / len(MODELS))


# ── Reporting ─────────────────────────────────────────────────────────────────
def report(train: pd.DataFrame, oof: dict, cfg: Config) -> float:
    """Print per-model + ensemble OOF (all rows) and honest day-49 R²."""
    y_clip = _clip(cfg, train["demand"].to_numpy())
    d49 = (train["day"] == 49).values

    log.info("=" * 65)
    for m in MODELS:
        p = _clip(cfg, oof[m])
        log.info("  %-4s  all=%.4f  day49=%.4f", m.upper(),
                 r2_score(y_clip, p), r2_score(y_clip[d49], p[d49]))

    ens_all = _ensemble(oof, cfg)
    r2_all = r2_score(y_clip, ens_all)
    r2_d49 = r2_score(y_clip[d49], ens_all[d49])

    log.info("  ENSEMBLE (equal weights)")
    log.info("    all=%.4f  day49=%.4f  gap=%.4f", r2_all, r2_d49, r2_all - r2_d49)
    log.info("  Est. competition score : %.2f", max(0.0, 100 * r2_d49))
    log.info("=" * 65)
    return r2_d49


# ── Submission ────────────────────────────────────────────────────────────────
def save_submission(test: pd.DataFrame, test_pred: dict, cfg: Config) -> None:
    demand = _ensemble(test_pred, cfg)
    sub = pd.DataFrame({"Index": test["Index"].to_numpy(), "demand": demand})

    assert len(sub) == len(test), "submission row count mismatch"
    assert list(sub.columns) == ["Index", "demand"], "submission columns mismatch"
    assert sub["demand"].between(cfg.pred_clip_lo, cfg.pred_clip_hi).all(), "demand out of range"

    sub.to_csv(cfg.out_path, index=False)
    log.info("Wrote %s  rows=%d  demand=[%.6f, %.6f]",
             cfg.out_path, len(sub), sub["demand"].min(), sub["demand"].max())


# ── Orchestration ─────────────────────────────────────────────────────────────
def main(cfg: Config = CFG) -> None:
    t0 = time.time()
    train, test = load_data(cfg)
    train, test, feats = build_features(train, test, cfg)
    oof, test_pred = train_cv(train, test, feats, cfg)
    report(train, oof, cfg)
    save_submission(test, test_pred, cfg)
    log.info("Done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
