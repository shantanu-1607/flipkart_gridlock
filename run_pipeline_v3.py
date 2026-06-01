"""
run_pipeline_v3.py — clean, fast, reproducible training pipeline.

Predicts traffic `demand` in [0, 1]; competition score = max(0, 100 * R2).

Design (see plan / HANDOFF.md / memory for the evidence behind each choice):
  * Trains the submission on FULL data (day-48 + day-49) via 5-fold CV. The test set is
    100% day-49, so discarding day-49 from training costs ~0.18 R2 — this is the single
    most important fix over the older notebook/scripts.
  * Two complementary GBMs (LightGBM + XGBoost), higher learning rate + early stopping.
    No 4-model stacking and no nested weight grid — within ~0.003 R2 for a fraction of the time.
  * Leak control: target features are OOF-encoded with seed 42; model CV uses a *different*
    seed (202) so the residual target-encoding leak is not credited to the models.
  * Honest validation: standard 5-fold OOF R2, plus the day-49-subset OOF R2, which mirrors
    the 100%-day-49 test set and tracks the real leaderboard far better than full OOF.

Feature engineering is reused unchanged from `exp_features.py` (the faithful, leak-aware replica).

Run:
    cd flipkart-grid-hackathon
    source f_env/bin/activate
    python run_pipeline_v3.py
"""
from __future__ import annotations

import time
import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
import lightgbm as lgb
import xgboost as xgb

import exp_features as F

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("v3")


# ── Config ───────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Config:
    train_path: str = "dataset/train.csv"
    test_path: str = "dataset/test.csv"
    out_path: str = "submission.csv"

    seed_te: int = 42        # target-encoding OOF seed
    seed_cv: int = 202       # model CV seed (deliberately != seed_te to avoid TE leak credit)
    n_folds: int = 5
    sw_strength: float = 5.0  # sample weight = 1 + sw_strength * demand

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


# ── Data loading & validation ────────────────────────────────────────────────
def load_data(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train/test and fail loudly on any structural problem."""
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


# ── Feature engineering (reused from exp_features) ───────────────────────────
def build_features(train: pd.DataFrame, test: pd.DataFrame, cfg: Config):
    """Static + leak-aware target features. Returns (train, test, feature_list)."""
    train, test, gh_lat, gh_lon, road_cols, weather_cols = F.add_static_features(
        train.copy(), test.copy())
    train, test, added = F.add_target_features(
        train, test, gh_lat, gh_lon, seed=cfg.seed_te,
        include_extremes=True, neighbor_oof=True)

    feats, seen = [], set()
    for f in list(F.BASE_FEATURES) + road_cols + weather_cols + added:
        if f not in seen:
            seen.add(f)
            feats.append(f)

    # Dispersion features (std) are NaN for singleton groups -> zero spread -> fill 0.
    std_cols = [f for f in feats if f.endswith("_std")]
    for df in (train, test):
        df[std_cols] = df[std_cols].fillna(0.0)

    # Feature-matrix sanity: aligned columns, no NaN/inf, non-empty.
    assert feats, "empty feature list"
    miss = [f for f in feats if f not in test.columns]
    assert not miss, f"features absent from test: {miss[:5]}"
    Xtr, Xte = train[feats], test[feats]
    if not np.isfinite(Xtr.to_numpy(dtype=np.float64)).all():
        raise ValueError("non-finite values in train feature matrix")
    if not np.isfinite(Xte.to_numpy(dtype=np.float64)).all():
        raise ValueError("non-finite values in test feature matrix")

    log.info("Built features: %d columns", len(feats))
    return train, test, feats


# ── Models ───────────────────────────────────────────────────────────────────
def make_lgb(cfg: Config) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=cfg.max_estimators, learning_rate=cfg.lr,
        max_depth=8, num_leaves=127, min_child_samples=50,
        subsample=0.75, colsample_bytree=0.55,
        reg_alpha=1.0, reg_lambda=3.0,
        random_state=cfg.seed_cv, n_jobs=-1, verbose=-1)


def make_xgb(cfg: Config) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=cfg.max_estimators, learning_rate=cfg.lr,
        max_depth=7, min_child_weight=8,
        subsample=0.75, colsample_bytree=0.55, colsample_bylevel=0.7,
        reg_alpha=1.0, reg_lambda=3.0, gamma=0.1,
        random_state=cfg.seed_cv, n_jobs=-1,
        early_stopping_rounds=cfg.es_rounds, eval_metric="rmse")


def _clip(cfg: Config, a: np.ndarray) -> np.ndarray:
    return np.clip(a, cfg.pred_clip_lo, cfg.pred_clip_hi)


# ── 5-fold training on full data ─────────────────────────────────────────────
def train_cv(train: pd.DataFrame, test: pd.DataFrame, feats: list[str], cfg: Config):
    """5-fold CV over the FULL training set. Raw target, sample-weighted, early-stopped.
    Returns dict of OOF arrays and averaged test predictions per model."""
    X, y = train[feats], train["demand"].to_numpy()
    Xte = test[feats]
    sw = (1.0 + cfg.sw_strength * y).astype(np.float32)

    n_tr, n_te = len(train), len(test)
    oof = {"lgb": np.zeros(n_tr), "xgb": np.zeros(n_tr)}
    test_pred = {"lgb": np.zeros(n_te), "xgb": np.zeros(n_te)}

    kf = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed_cv)
    y_clip = _clip(cfg, y)
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
        t0 = time.time()
        Xtr, Xval = X.iloc[tr_idx], X.iloc[val_idx]
        ytr, yval = y[tr_idx], y[val_idx]
        swtr = sw[tr_idx]

        try:
            m_lgb = make_lgb(cfg)
            m_lgb.fit(Xtr, ytr, sample_weight=swtr, eval_set=[(Xval, yval)],
                      callbacks=[lgb.early_stopping(cfg.es_rounds), lgb.log_evaluation(0)])
            oof["lgb"][val_idx] = m_lgb.predict(Xval)
            test_pred["lgb"] += m_lgb.predict(Xte) / cfg.n_folds

            m_xgb = make_xgb(cfg)
            m_xgb.fit(Xtr, ytr, sample_weight=swtr, eval_set=[(Xval, yval)], verbose=False)
            oof["xgb"][val_idx] = m_xgb.predict(Xval)
            test_pred["xgb"] += m_xgb.predict(Xte) / cfg.n_folds
        except Exception as e:  # fail loud, never silently skip a fold
            raise RuntimeError(f"fold {fold} training failed: {e}") from e

        r_lgb = r2_score(y_clip[val_idx], _clip(cfg, oof["lgb"][val_idx]))
        r_xgb = r2_score(y_clip[val_idx], _clip(cfg, oof["xgb"][val_idx]))
        log.info("fold %d  LGB=%.4f  XGB=%.4f  (%.1fs)", fold, r_lgb, r_xgb, time.time() - t0)

    return oof, test_pred


# ── Blend ────────────────────────────────────────────────────────────────────
def blend_weight(oof: dict, y_clip: np.ndarray, cfg: Config) -> float:
    """Pick LGB weight w (pred = w*lgb + (1-w)*xgb) by a cheap 1-D OOF scan.
    Default to the 0.5 mean unless a weight beats it by >= 0.001 R2."""
    p_lgb, p_xgb = _clip(cfg, oof["lgb"]), _clip(cfg, oof["xgb"])
    base = r2_score(y_clip, _clip(cfg, 0.5 * p_lgb + 0.5 * p_xgb))
    best_w, best_r2 = 0.5, base
    for w in np.arange(0.0, 1.0001, 0.05):
        r2 = r2_score(y_clip, _clip(cfg, w * p_lgb + (1 - w) * p_xgb))
        if r2 > best_r2:
            best_w, best_r2 = float(w), r2
    if best_r2 - base < 0.001:
        best_w = 0.5
    log.info("blend  w_lgb=%.2f  (mean R2=%.4f, best R2=%.4f)", best_w, base, best_r2)
    return best_w


# ── Reporting ────────────────────────────────────────────────────────────────
def report(train: pd.DataFrame, oof: dict, w: float, cfg: Config) -> float:
    """Print OOF (all) and the honest day-49-subset OOF R2. Returns day-49 R2."""
    y_clip = _clip(cfg, train["demand"].to_numpy())
    ens = _clip(cfg, w * _clip(cfg, oof["lgb"]) + (1 - w) * _clip(cfg, oof["xgb"]))

    r2_all = r2_score(y_clip, ens)
    d49 = (train["day"] == 49).to_numpy()
    r2_d49 = r2_score(y_clip[d49], ens[d49])

    log.info("=" * 60)
    log.info("OOF R2 (all rows)            : %.4f", r2_all)
    log.info("OOF R2 (day-49 only, honest) : %.4f   <- tracks leaderboard", r2_d49)
    log.info("optimism gap (all - day49)   : %.4f", r2_all - r2_d49)
    log.info("est. competition score       : %.2f", max(0.0, 100 * r2_d49))
    log.info("=" * 60)
    return r2_d49


# ── Submission ───────────────────────────────────────────────────────────────
def save_submission(test: pd.DataFrame, test_pred: dict, w: float, cfg: Config) -> None:
    demand = _clip(cfg, w * _clip(cfg, test_pred["lgb"]) + (1 - w) * _clip(cfg, test_pred["xgb"]))
    sub = pd.DataFrame({"Index": test["Index"].to_numpy(), "demand": demand})

    assert len(sub) == len(test), "submission row count mismatch"
    assert list(sub.columns) == ["Index", "demand"], "submission columns mismatch"
    assert sub["demand"].between(cfg.pred_clip_lo, cfg.pred_clip_hi).all(), "demand out of range"

    sub.to_csv(cfg.out_path, index=False)
    log.info("Wrote %s  rows=%d  demand=[%.6f, %.6f]",
             cfg.out_path, len(sub), sub["demand"].min(), sub["demand"].max())


# ── Orchestration ────────────────────────────────────────────────────────────
def main(cfg: Config = CFG) -> None:
    t0 = time.time()
    train, test = load_data(cfg)
    train, test, feats = build_features(train, test, cfg)
    oof, test_pred = train_cv(train, test, feats, cfg)

    y_clip = _clip(cfg, train["demand"].to_numpy())
    w = blend_weight(oof, y_clip, cfg)
    report(train, oof, w, cfg)
    save_submission(test, test_pred, w, cfg)
    log.info("Done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
