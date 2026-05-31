"""
Evidence-based config search on a FAITHFUL holdout.

Validation mirrors the real submission: the test set is 100% day-49, and the real
model gets to train on day-49 rows. So we hold out 20% of day-49 as pseudo-test
and train on (day-48 + remaining 80% of day-49). Target features are computed only
from the pseudo-train rows, so the held-out rows never leak into their own encoding.

Fast LightGBM-only proxy (lr=0.03, early stopping) — we want RELATIVE comparisons
to pick a config, not the final heavy ensemble number.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
import exp_features as F

RAW_TRAIN = pd.read_csv('dataset/train.csv')
RAW_TEST = pd.read_csv('dataset/test.csv')


def build_static():
    tr = RAW_TRAIN.copy()
    te = RAW_TEST.copy()
    tr, te, gh_lat, gh_lon, road_cols, weather_cols = F.add_static_features(tr, te)
    return tr, gh_lat, gh_lon, road_cols, weather_cols


STATIC_TRAIN, GH_LAT, GH_LON, ROAD_COLS, WEATHER_COLS = build_static()


def feature_list(added, include_extremes):
    feats = list(F.BASE_FEATURES) + ROAD_COLS + WEATHER_COLS + added
    # de-dup preserving order
    seen, out = set(), []
    for f in feats:
        if f not in seen:
            seen.add(f); out.append(f)
    return out


def evaluate(scheme='full', transform='log1p', sw_strength=10,
             include_extremes=False, neighbor_oof=True, split_seeds=(0, 1, 2)):
    scores = []
    for sd in split_seeds:
        day49 = STATIC_TRAIN[STATIC_TRAIN['day'] == 49]
        day48 = STATIC_TRAIN[STATIC_TRAIN['day'] == 48]
        ho49, keep49 = train_test_split(day49, test_size=0.5, random_state=sd)
        # pseudo_val = held-out 50% of day49 (≈3936 rows, decent sample)
        if scheme == 'full':
            ptrain = pd.concat([day48, keep49], ignore_index=True)
        elif scheme == 'day48_only':
            ptrain = day48.reset_index(drop=True)
        else:
            raise ValueError(scheme)
        pval = ho49.reset_index(drop=True)

        ptrain = ptrain.copy(); pval = pval.copy()
        ptrain, pval, added = F.add_target_features(
            ptrain, pval, GH_LAT, GH_LON, seed=42,
            include_extremes=include_extremes, neighbor_oof=neighbor_oof)
        feats = feature_list(added, include_extremes)

        Xtr, Xval = ptrain[feats], pval[feats]
        ytr_raw = ptrain['demand'].values
        yval_raw = pval['demand'].values
        ytr = np.log1p(ytr_raw) if transform == 'log1p' else ytr_raw

        if sw_strength > 0:
            sw = (1 + sw_strength * ytr_raw).astype(np.float32)
        else:
            sw = None

        # internal early-stopping split (never touches pval)
        idx = np.arange(len(Xtr))
        itr, ies = train_test_split(idx, test_size=0.1, random_state=1)
        m = lgb.LGBMRegressor(
            n_estimators=4000, learning_rate=0.03,
            max_depth=8, num_leaves=127, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.6,
            reg_alpha=0.5, reg_lambda=2.0,
            random_state=42, n_jobs=-1, verbose=-1)
        m.fit(Xtr.iloc[itr], ytr[itr],
              sample_weight=(sw[itr] if sw is not None else None),
              eval_set=[(Xtr.iloc[ies], ytr[ies])],
              callbacks=[lgb.early_stopping(80), lgb.log_evaluation(0)])
        pred = m.predict(Xval)
        if transform == 'log1p':
            pred = np.expm1(pred)
        pred = np.clip(pred, 0, 1.0)
        scores.append(r2_score(yval_raw, pred))
    return float(np.mean(scores)), float(np.std(scores))


def line(label, mean, std):
    print(f"  {label:<34} R² = {mean:.4f}  (±{std:.4f})")


if __name__ == '__main__':
    print("=" * 64)
    print("EXPERIMENT 1 — Training data scheme (the suspected big fix)")
    print("  fixed: transform=log1p, sw=10, no extremes, neighbor_oof")
    print("=" * 64)
    m_full = evaluate(scheme='full')
    m_d48 = evaluate(scheme='day48_only')
    line("full (day48 + day49 train)", *m_full)
    line("day48_only (current submission!)", *m_d48)
    print(f"  >>> full beats day48_only by {m_full[0]-m_d48[0]:+.4f}")

    print("\n" + "=" * 64)
    print("EXPERIMENT 2 — Target transform (scheme=full)")
    print("=" * 64)
    m_log = m_full  # already computed
    m_raw = evaluate(scheme='full', transform='raw')
    line("log1p", *m_log)
    line("raw demand", *m_raw)
    best_transform = 'raw' if m_raw[0] > m_log[0] else 'log1p'
    print(f"  >>> best transform: {best_transform}")

    print("\n" + "=" * 64)
    print(f"EXPERIMENT 3 — Sample weight strength (scheme=full, {best_transform})")
    print("=" * 64)
    sw_results = {}
    for s in [0, 5, 10, 20]:
        sw_results[s] = evaluate(scheme='full', transform=best_transform, sw_strength=s)
        line(f"sw = 1 + {s}*demand", *sw_results[s])
    best_sw = max(sw_results, key=lambda k: sw_results[k][0])
    print(f"  >>> best sw strength: {best_sw}")

    print("\n" + "=" * 64)
    print(f"EXPERIMENT 4 — gh_max/min/range (scheme=full, {best_transform}, sw={best_sw})")
    print("=" * 64)
    m_noext = evaluate(scheme='full', transform=best_transform, sw_strength=best_sw, include_extremes=False)
    m_ext = evaluate(scheme='full', transform=best_transform, sw_strength=best_sw, include_extremes=True)
    line("without extremes (current)", *m_noext)
    line("with gh_max/min/range", *m_ext)
    use_ext = m_ext[0] > m_noext[0]
    print(f"  >>> include extremes: {use_ext}")

    print("\n" + "=" * 64)
    print(f"EXPERIMENT 5 — neighbor_demand OOF vs leaky (scheme=full, {best_transform}, sw={best_sw})")
    print("=" * 64)
    m_oof = evaluate(scheme='full', transform=best_transform, sw_strength=best_sw, include_extremes=use_ext, neighbor_oof=True)
    m_leak = evaluate(scheme='full', transform=best_transform, sw_strength=best_sw, include_extremes=use_ext, neighbor_oof=False)
    line("neighbor OOF (clean)", *m_oof)
    line("neighbor leaky (current)", *m_leak)
    print(f"  >>> use OOF: {m_oof[0] >= m_leak[0]}")

    print("\n" + "=" * 64)
    print("WINNING CONFIG")
    print(f"  scheme=full  transform={best_transform}  sw={best_sw}  "
          f"extremes={use_ext}  neighbor_oof=True")
    print(f"  best holdout R² ≈ {m_oof[0]:.4f}")
    print("=" * 64)
