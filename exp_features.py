"""
Faithful replica of the notebook's feature engineering, refactored so target-
based features can be computed from an arbitrary 'train' partition (OOF) and
mapped onto an arbitrary 'holdout' partition (full-train map) — exactly like the
notebook does train vs test, but parameterised so we can validate honestly.

Used only by experiment scripts to make evidence-based config decisions.
The notebook remains the source of truth for the final submission.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree

BASE32 = '0123456789bcdefghjkmnpqrstuvwxyz'


def decode_geohash(gh, lat_lo=-90.0, lat_hi=90.0, lon_lo=-180.0, lon_hi=180.0):
    even = True
    for ch in gh:
        cd = BASE32.index(ch)
        for mask in [16, 8, 4, 2, 1]:
            if even:
                mid = (lon_lo + lon_hi) / 2
                if cd & mask:
                    lon_lo = mid
                else:
                    lon_hi = mid
            else:
                mid = (lat_lo + lat_hi) / 2
                if cd & mask:
                    lat_lo = mid
                else:
                    lat_hi = mid
            even = not even
    return (lat_lo + lat_hi) / 2, (lon_lo + lon_hi) / 2


def add_static_features(train, test):
    """Geohash, time, categorical, interaction features — no target dependence.
    Temperature imputation and frequency encodings use TRAIN stats only.
    Returns (train, test, gh_lat, gh_lon, road_cols, weather_cols)."""
    all_gh = list(set(list(train['geohash']) + list(test['geohash'])))
    gh_lat, gh_lon = {}, {}
    for gh in all_gh:
        la, lo = decode_geohash(gh)
        gh_lat[gh], gh_lon[gh] = la, lo

    for df in [train, test]:
        df['tmin'] = df['timestamp'].str.split(':').str[0].astype(int) * 60 \
                   + df['timestamp'].str.split(':').str[1].astype(int)
        df['hour'] = df['tmin'] // 60
        df['tod_bucket'] = df['tmin'] // 30
        df['quarter'] = df['tmin'] // 15
        df['min_sin'] = np.sin(2 * np.pi * df['tmin'] / 1440)
        df['min_cos'] = np.cos(2 * np.pi * df['tmin'] / 1440)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['lat'] = df['geohash'].map(gh_lat)
        df['lon'] = df['geohash'].map(gh_lon)
        df['gh_prefix5'] = df['geohash'].str[:5]
        df['gh_prefix4'] = df['geohash'].str[:4]
        df['gh_prefix3'] = df['geohash'].str[:3]
        df['gh_hour'] = df['geohash'] + '_' + df['hour'].astype(str)
        df['gh_bucket'] = df['geohash'] + '_' + df['tod_bucket'].astype(str)
        df['gh_quarter'] = df['geohash'] + '_' + df['quarter'].astype(str)
        df['prefix5_hour'] = df['gh_prefix5'] + '_' + df['hour'].astype(str)
        df['is_morning_rush'] = ((df['hour'] >= 7) & (df['hour'] <= 10)).astype(int)
        df['is_evening_rush'] = ((df['hour'] >= 16) & (df['hour'] <= 20)).astype(int)
        df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
        df['temp_missing'] = df['Temperature'].isna().astype(int)

    # Temperature imputation from TRAIN stats
    temp_by_gh_hour = train.groupby(['geohash', 'hour'])['Temperature'].median()
    temp_by_gh = train.groupby('geohash')['Temperature'].median()
    glob_temp = train['Temperature'].median()
    for df in [train, test]:
        mask = df['Temperature'].isna()
        if mask.any():
            keys = list(zip(df.loc[mask, 'geohash'], df.loc[mask, 'hour']))
            df.loc[mask, 'Temperature'] = [temp_by_gh_hour.get(k, np.nan) for k in keys]
            still = df['Temperature'].isna()
            df.loc[still, 'Temperature'] = df.loc[still, 'geohash'].map(temp_by_gh)
            df['Temperature'] = df['Temperature'].fillna(glob_temp)

    # Categorical encodings
    for df in [train, test]:
        df['LargeVehicles_e'] = (df['LargeVehicles'] == 'Allowed').astype(int)
        df['Landmarks_e'] = (df['Landmarks'] == 'Yes').astype(int)

    road_d = pd.get_dummies(pd.concat([train['RoadType'], test['RoadType']]), prefix='road', dummy_na=True)
    tr_r = road_d.iloc[:len(train)].reset_index(drop=True)
    te_r = road_d.iloc[len(train):].reset_index(drop=True)
    for c in tr_r.columns:
        train[c] = tr_r[c].astype(int); test[c] = te_r[c].astype(int)
    wx = pd.get_dummies(pd.concat([train['Weather'], test['Weather']]), prefix='weather', dummy_na=True)
    tr_w = wx.iloc[:len(train)].reset_index(drop=True)
    te_w = wx.iloc[len(train):].reset_index(drop=True)
    for c in tr_w.columns:
        train[c] = tr_w[c].astype(int); test[c] = te_w[c].astype(int)
    road_cols = [c for c in train.columns if c.startswith('road_')]
    weather_cols = [c for c in train.columns if c.startswith('weather_')]

    for df in [train, test]:
        df['temp_x_hour'] = df['Temperature'] * df['hour']
        df['lanes_x_road'] = df['NumberofLanes'] * df['LargeVehicles_e']
        df['lanes_x_hour'] = df['NumberofLanes'] * df['hour']
        df['lat_x_lon'] = df['lat'] * df['lon']
        df['temp_x_lanes'] = df['Temperature'] * df['NumberofLanes']
        df['rush_x_lanes'] = (df['is_morning_rush'] + df['is_evening_rush']) * df['NumberofLanes']
        df['temp_sq'] = df['Temperature'] ** 2
        df['lat_x_hour'] = df['lat'] * df['hour']
        df['lon_x_hour'] = df['lon'] * df['hour']
        df['temp_x_landmark'] = df['Temperature'] * df['Landmarks_e']
        df['temp_x_large'] = df['Temperature'] * df['LargeVehicles_e']
        df['hour_sq'] = df['hour'] ** 2
        df['tmin_sq'] = df['tmin'] ** 2
        df['lat_sq'] = df['lat'] ** 2
        df['lon_sq'] = df['lon'] ** 2
        df['lanes_sq'] = df['NumberofLanes'] ** 2
        df['rush_any'] = ((df['is_morning_rush'] + df['is_evening_rush']) > 0).astype(int)
        df['rush_x_large'] = df['rush_any'] * df['LargeVehicles_e']
        df['rush_x_landmark'] = df['rush_any'] * df['Landmarks_e']
        df['night_x_lanes'] = df['is_night'] * df['NumberofLanes']
        df['night_x_temp'] = df['is_night'] * df['Temperature']
        df['lat_x_tmin'] = df['lat'] * df['tmin']
        df['lon_x_tmin'] = df['lon'] * df['tmin']
        df['gh_char0'] = df['geohash'].str[0].map({c: i for i, c in enumerate(BASE32)})
        df['gh_char5'] = df['geohash'].str[5].map({c: i for i, c in enumerate(BASE32)})
        df['gh_weather'] = df['geohash'] + '_' + df['Weather'].fillna('NA')
        df['gh_road'] = df['geohash'] + '_' + df['RoadType'].fillna('NA')
        df['gh_large'] = df['geohash'] + '_' + df['LargeVehicles']
        df['p5_bucket'] = df['gh_prefix5'] + '_' + df['tod_bucket'].astype(str)
        df['gh_rush'] = df['geohash'] + '_' + df['rush_any'].astype(str)

    gh_freq = train['geohash'].value_counts().to_dict()
    p5_freq = train['gh_prefix5'].value_counts().to_dict()
    p4_freq = train['gh_prefix4'].value_counts().to_dict()
    for df in [train, test]:
        df['gh_freq'] = df['geohash'].map(gh_freq).fillna(0)
        df['p5_freq'] = df['gh_prefix5'].map(p5_freq).fillna(0)
        df['p4_freq'] = df['gh_prefix4'].map(p4_freq).fillna(0)

    return train, test, gh_lat, gh_lon, road_cols, weather_cols


TE_COL_DEFS = {
    'geohash': 10, 'gh_prefix5': 15, 'gh_prefix4': 20, 'gh_prefix3': 25,
    'hour': 30, 'tmin': 30, 'gh_hour': 8, 'gh_bucket': 6,
    'tod_bucket': 30, 'gh_quarter': 5, 'prefix5_hour': 12, 'quarter': 25,
}
EXTRA_TE = {'gh_weather': 5, 'gh_road': 5, 'gh_large': 5, 'p5_bucket': 8, 'gh_rush': 5}


def add_target_features(tr, ho, gh_lat, gh_lon, seed=42, include_extremes=False,
                        neighbor_oof=True):
    """Compute target-encoded / aggregation / neighbor features.
    OOF on `tr`, full-`tr`-map on `ho`. Mirrors the notebook's train/test logic.
    Returns (tr, ho, feat_names_added)."""
    GM = tr['demand'].mean()
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    added = []

    def oof_map(col, m):
        oof = np.zeros(len(tr))
        for ti, vi in kf.split(tr):
            agg = tr.iloc[ti].groupby(col)['demand'].agg(['count', 'mean'])
            sm = (agg['count'] * agg['mean'] + m * GM) / (agg['count'] + m)
            oof[vi] = tr.iloc[vi][col].map(sm).fillna(GM).values
        tr['te_' + col] = oof
        agg = tr.groupby(col)['demand'].agg(['count', 'mean'])
        sm = (agg['count'] * agg['mean'] + m * GM) / (agg['count'] + m)
        ho['te_' + col] = ho[col].map(sm).fillna(GM).values
        added.append('te_' + col)

    for col, m in TE_COL_DEFS.items():
        oof_map(col, m)
    for col, m in EXTRA_TE.items():
        oof_map(col, m)

    # Aggregation features
    agg_specs = [
        ('geohash', 'std', 0, 'te_geohash_std'),
        ('geohash', lambda x: x.quantile(0.5), GM, 'gh_med'),
        ('geohash', lambda x: x.quantile(0.25), GM, 'gh_q25'),
        ('geohash', lambda x: x.quantile(0.75), GM, 'gh_q75'),
        ('geohash', lambda x: x.quantile(0.1), GM, 'gh_q10'),
        ('geohash', lambda x: x.quantile(0.9), GM, 'gh_q90'),
        ('gh_prefix5', 'std', 0, 'p5_std'),
        ('gh_prefix5', lambda x: x.quantile(0.5), GM, 'p5_med'),
    ]
    if include_extremes:
        agg_specs += [
            ('geohash', 'max', GM, 'gh_max'),
            ('geohash', 'min', 0, 'gh_min'),
        ]
    for col_name, fn, fill, feat in agg_specs:
        oof = np.zeros(len(tr))
        for ti, vi in kf.split(tr):
            agg = tr.iloc[ti].groupby(col_name)['demand'].agg(fn)
            if isinstance(agg, pd.Series):
                agg = agg.fillna(fill)
            oof[vi] = tr.iloc[vi][col_name].map(agg).fillna(fill).values
        tr[feat] = oof
        agg_full = tr.groupby(col_name)['demand'].agg(fn)
        if isinstance(agg_full, pd.Series):
            agg_full = agg_full.fillna(fill)
        ho[feat] = ho[col_name].map(agg_full).fillna(fill)
        added.append(feat)
    if include_extremes:
        tr['gh_range'] = tr['gh_max'] - tr['gh_min']
        ho['gh_range'] = ho['gh_max'] - ho['gh_min']
        added.append('gh_range')

    # gh_hour / gh_bucket stats
    for gcols, an, fill, feat in [
        (['geohash', 'hour'], 'median', GM, 'gh_hour_med'),
        (['geohash', 'hour'], 'std', 0, 'gh_hour_std'),
        (['geohash', 'tod_bucket'], 'median', GM, 'gh_bucket_med'),
        (['geohash', 'tod_bucket'], 'std', 0, 'gh_bucket_std'),
    ]:
        oof = np.zeros(len(tr))
        for ti, vi in kf.split(tr):
            agg = tr.iloc[ti].groupby(gcols)['demand'].agg(an)
            lk = tr.iloc[vi].set_index(gcols).index
            oof[vi] = [agg.get(k, fill) for k in lk]
        tr[feat] = oof
        agg_full = tr.groupby(gcols)['demand'].agg(an)
        lk = ho.set_index(gcols).index
        ho[feat] = [agg_full.get(k, fill) for k in lk]
        added.append(feat)

    # neighbor_demand
    unique_ghs = list(gh_lat.keys())
    coords = np.radians([[gh_lat[g], gh_lon[g]] for g in unique_ghs])
    tree = BallTree(coords, metric='haversine')
    _, idx_mat = tree.query(coords, k=6)
    glob_mean = tr['demand'].mean()
    if neighbor_oof:
        # OOF: per-fold geohash means, neighbor avg from other folds
        oof = np.zeros(len(tr))
        for ti, vi in kf.split(tr):
            gh_mean = tr.iloc[ti].groupby('geohash')['demand'].mean().to_dict()
            nmean = {}
            for i, gh in enumerate(unique_ghs):
                ngh = [unique_ghs[j] for j in idx_mat[i, 1:]]
                nmean[gh] = np.mean([gh_mean.get(g, glob_mean) for g in ngh])
            oof[vi] = tr.iloc[vi]['geohash'].map(nmean).fillna(glob_mean).values
        tr['neighbor_demand'] = oof
    else:
        gh_mean = tr.groupby('geohash')['demand'].mean().to_dict()
        nmean = {}
        for i, gh in enumerate(unique_ghs):
            ngh = [unique_ghs[j] for j in idx_mat[i, 1:]]
            nmean[gh] = np.mean([gh_mean.get(g, glob_mean) for g in ngh])
        tr['neighbor_demand'] = tr['geohash'].map(nmean).fillna(glob_mean)
    gh_mean_full = tr.groupby('geohash')['demand'].mean().to_dict()
    nmean_full = {}
    for i, gh in enumerate(unique_ghs):
        ngh = [unique_ghs[j] for j in idx_mat[i, 1:]]
        nmean_full[gh] = np.mean([gh_mean_full.get(g, glob_mean) for g in ngh])
    ho['neighbor_demand'] = ho['geohash'].map(nmean_full).fillna(glob_mean)
    added.append('neighbor_demand')

    return tr, ho, added


BASE_FEATURES = [
    'day', 'tmin', 'hour', 'tod_bucket', 'quarter',
    'min_sin', 'min_cos', 'hour_sin', 'hour_cos',
    'lat', 'lon', 'NumberofLanes', 'Temperature', 'temp_missing',
    'LargeVehicles_e', 'Landmarks_e',
    'is_morning_rush', 'is_evening_rush', 'is_night',
    'gh_freq',
    'temp_x_hour', 'lanes_x_road', 'lanes_x_hour', 'lat_x_lon',
    'temp_x_lanes', 'rush_x_lanes', 'temp_sq', 'lat_x_hour', 'lon_x_hour',
    'temp_x_landmark', 'temp_x_large', 'hour_sq', 'tmin_sq',
    'lat_sq', 'lon_sq', 'lanes_sq', 'rush_any', 'rush_x_large',
    'rush_x_landmark', 'night_x_lanes', 'night_x_temp',
    'lat_x_tmin', 'lon_x_tmin', 'gh_char0', 'gh_char5',
    'p5_freq', 'p4_freq',
]
