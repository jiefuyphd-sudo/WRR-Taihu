"""
dataloader.py
"""
import numpy as np
import pandas as pd
import torch


def safe_read_csv(path, encodings=("utf-8-sig", "utf-8", "gbk", "gb2312", "latin1")):
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    raise IOError(f"Cannot read {path}")


BASE_FEATURE_COLS = [
    'WT', 'pH', 'DO', 'CODMn', 'NH3-N',
    'TP', 'TN', 'Chl-a', 'Inflow', 'Outflow'
]
IS_LAKE_COL = 'is_lake'
MONTH_SIN_COL = 'month_sin'
MONTH_COS_COL = 'month_cos'

ALL_FEATURE_COLS = BASE_FEATURE_COLS + [IS_LAKE_COL, MONTH_SIN_COL, MONTH_COS_COL]

TARGET_FEATURE_NAME = 'Chl-a'
TARGET_FEATURE_IDX = ALL_FEATURE_COLS.index(TARGET_FEATURE_NAME)

INPUT_FEATURE_COLS = [
    'WT', 'pH', 'DO', 'CODMn', 'NH3-N',
    'TP', 'TN', 'Inflow', 'Outflow',
    'is_lake', 'month_sin', 'month_cos'
]
INPUT_FEATURE_IDX = [ALL_FEATURE_COLS.index(c) for c in INPUT_FEATURE_COLS]

FLOW_COLS = ['Inflow', 'Outflow']
TN_COL = 'TN'

STATION_COL_ORI = 'Station_ID'
STATION_COL_SYN = 'Station_Code'
TIME_COL = 'Date'
SAMPLE_COL = 'Sample_ID'
LAKE_ID_MIN, LAKE_ID_MAX = 23, 51


def to_month_start(s):
    return pd.to_datetime(s).dt.to_period('M').dt.to_timestamp()


def make_is_lake_vec(stations_order):
    is_lake = np.zeros(len(stations_order), dtype=np.float32)
    for i, sid in enumerate(stations_order):
        try:
            if LAKE_ID_MIN <= int(sid) <= LAKE_ID_MAX:
                is_lake[i] = 1.0
        except Exception:
            pass
    return is_lake


def get_lake_node_idx_from_station_ids(stations_order):
    lake_ids = set(range(LAKE_ID_MIN, LAKE_ID_MAX + 1))
    return np.array([i for i, sid in enumerate(stations_order)
                     if int(sid) in lake_ids], dtype=int)


def apply_structural_fill(data_TFV, stations_order):
    is_lake = make_is_lake_vec(stations_order).astype(bool)
    flow_idx = [BASE_FEATURE_COLS.index(c) for c in FLOW_COLS]
    tn_idx = BASE_FEATURE_COLS.index(TN_COL)
    for fi in flow_idx:
        data_TFV[:, fi, is_lake] = 0.0
    data_TFV[:, tn_idx, ~is_lake] = 0.0
    return data_TFV


def add_month_encoding(data_TFV, times_order):
    T, _, V = data_TFV.shape
    months = np.array([ts.month for ts in times_order], dtype=np.float32)
    sin_f = np.tile(np.sin(2 * np.pi * months / 12)[:, None, None], (1, 1, V))
    cos_f = np.tile(np.cos(2 * np.pi * months / 12)[:, None, None], (1, 1, V))
    return np.concatenate([data_TFV, sin_f, cos_f], axis=1)


def csv_to_TFV(csv_path, station_col, time_col=TIME_COL,
               stations_order=None, times_order=None):
    df = safe_read_csv(csv_path)
    df[time_col] = to_month_start(df[time_col])
    for c in BASE_FEATURE_COLS:
        if c not in df.columns: df[c] = 0.0
    if stations_order is None:
        stations_order = sorted(df[station_col].unique().tolist())
    if times_order is None:
        times_order = sorted(df[time_col].unique().tolist())
    T, V = len(times_order), len(stations_order)
    base = np.zeros((T, len(BASE_FEATURE_COLS), V), dtype=np.float32)
    for f_idx, feat in enumerate(BASE_FEATURE_COLS):
        pv = df.pivot(index=time_col, columns=station_col, values=feat).reindex(
            index=times_order, columns=stations_order).fillna(0.0)
        base[:, f_idx, :] = pv.values.astype(np.float32)
    is_lf = np.tile(make_is_lake_vec(stations_order)[None, None, :], (T, 1, 1))
    data = np.concatenate([base, is_lf], axis=1)
    data = apply_structural_fill(data, stations_order)
    data = add_month_encoding(data, times_order)
    return data, stations_order, times_order


def synthetic_csv_to_list_TFV(csv_path, sample_col, station_col, time_col,
                              stations_order, times_order):
    df = safe_read_csv(csv_path)
    df[time_col] = to_month_start(df[time_col])
    for c in BASE_FEATURE_COLS:
        if c not in df.columns: df[c] = 0.0
    # The generator produces each target after the conditioning history.
    # Do not fabricate zero-valued records for the initial history months.
    real_dates = pd.DatetimeIndex(times_order)
    dates = pd.DatetimeIndex(df[time_col].unique()).sort_values()
    if dates.empty or not dates.equals(real_dates[-len(dates):]):
        raise ValueError("Synthetic target dates must match the end of the training calendar.")
    times_order = dates
    sample_ids = sorted(df[sample_col].unique().tolist())
    is_lf = np.tile(make_is_lake_vec(stations_order)[None, None, :], (len(times_order), 1, 1))
    samples = []
    for sid in sample_ids:
        dfi = df[df[sample_col] == sid].copy()
        if (len(dfi) != len(dates) * len(stations_order)
                or dfi[time_col].nunique() != len(dates)
                or set(dfi[station_col]) != set(stations_order)):
            raise ValueError(f"Incomplete synthetic date/station grid for realization {sid}")
        T, V = len(times_order), len(stations_order)
        base = np.zeros((T, len(BASE_FEATURE_COLS), V), dtype=np.float32)
        for f_idx, feat in enumerate(BASE_FEATURE_COLS):
            pv = dfi.pivot(index=time_col, columns=station_col, values=feat).reindex(
                index=times_order, columns=stations_order).fillna(0.0)
            base[:, f_idx, :] = pv.values.astype(np.float32)
        data = np.concatenate([base, is_lf], axis=1)
        data = apply_structural_fill(data, stations_order)
        data = add_month_encoding(data, times_order)
        samples.append(data)
    return samples, stations_order, times_order


def fit_standard_scaler(train_samples, lake_mask=None, eps=1e-8,
                        no_scale=(IS_LAKE_COL, MONTH_SIN_COL, MONTH_COS_COL)):
    # Global normalization by feature
    all_tr = np.concatenate(train_samples, axis=0)
    mean = np.nanmean(all_tr, axis=(0, 2)).reshape(-1, 1)
    std = np.nanstd(all_tr, axis=(0, 2)).reshape(-1, 1)
    std = np.maximum(std, eps)
    # Some variables are observed at only one station type, with the other type
    # filled by structural zeros. Fit their statistics on the observed nodes only,
    # so the placeholder zeros do not bias the normalization of the real values.
    # TN is observed at lake-zone stations (river TN is a structural zero);
    # Inflow/Outflow are observed at river stations (lake-zone flow is a structural zero).
    if lake_mask is not None:
        river_mask = ~lake_mask
        tn_idx = ALL_FEATURE_COLS.index(TN_COL)
        mean[tn_idx, 0] = np.nanmean(all_tr[:, tn_idx, lake_mask])
        std[tn_idx, 0] = max(float(np.nanstd(all_tr[:, tn_idx, lake_mask])), eps)
        for fc in FLOW_COLS:
            f_idx = ALL_FEATURE_COLS.index(fc)
            mean[f_idx, 0] = np.nanmean(all_tr[:, f_idx, river_mask])
            std[f_idx, 0] = max(float(np.nanstd(all_tr[:, f_idx, river_mask])), eps)
    for col in no_scale:
        if col in ALL_FEATURE_COLS:
            idx = ALL_FEATURE_COLS.index(col)
            mean[idx, 0] = 0.0
            std[idx, 0] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standard_scaler(data_TFV, mean, std):
    return (data_TFV - mean[None, :, :]) / std[None, :, :]


def make_supervised_xy(data_norm_TFV, window_size, target_feature_idx,
                       target_nodes, input_feature_idx):
    T = data_norm_TFV.shape[0]
    num = T - window_size + 1
    if num <= 0: raise ValueError(f"T={T} < window_size={window_size}")
    X = np.zeros((num, len(input_feature_idx), window_size, data_norm_TFV.shape[2]), np.float32)
    Y = np.zeros((num, len(target_nodes)), np.float32)
    for i in range(num):
        head, tail = i, i + window_size
        X[i] = data_norm_TFV[head:tail, :, :][:, input_feature_idx, :].transpose(1, 0, 2)
        # Note: The extracted Y is already globally normalized
        Y[i] = data_norm_TFV[tail - 1, target_feature_idx, target_nodes]
    return X, Y


def build_dataset_for_gnn_chla_lakes(
        original_train_csv, synthetic_train_csv, original_test_csv,
        window_size=6, device="cpu", fit_scaler_on="train_original",
        scaler_save_path=None, val_ratio=0.15, **kwargs):
    # 1. Read data
    ori_TFV, stations, times_train = csv_to_TFV(original_train_csv, STATION_COL_ORI)
    lake_idx = get_lake_node_idx_from_station_ids(stations)

    # Check if synthetic data path is provided
    if synthetic_train_csv:
        syn_list, _, _ = synthetic_csv_to_list_TFV(
            synthetic_train_csv, SAMPLE_COL, STATION_COL_SYN, TIME_COL, stations, times_train)
    else:
        syn_list = []  # Empty path means no synthetic data

    test_TFV, _, times_test = csv_to_TFV(original_test_csv, STATION_COL_ORI, stations_order=stations)

    # 2. Global Feature-level Normalization
    train_raw = [ori_TFV] + syn_list
    fit_data = [ori_TFV] if fit_scaler_on == "train_original" else train_raw
    lake_mask = make_is_lake_vec(stations).astype(bool)
    mean, std = fit_standard_scaler(fit_data, lake_mask=lake_mask)

    # All features in train_norm and test_norm (including Chlorophyll-a) are now globally normalized
    train_norm = [apply_standard_scaler(d, mean, std) for d in train_raw]
    test_norm = apply_standard_scaler(test_TFV, mean, std)

    # 3. Sliding Window
    Xtr_l, Ytr_l = [], []
    Xval, Yval = None, None
    for idx, d in enumerate(train_norm):
        Xi, Yi = make_supervised_xy(d, window_size, TARGET_FEATURE_IDX, lake_idx, INPUT_FEATURE_IDX)
        if idx == 0:
            vs = int(len(Xi) * val_ratio)
            ts_end = len(Xi) - vs
            Xval, Yval = Xi[ts_end:], Yi[ts_end:]
            Xi, Yi = Xi[:ts_end], Yi[:ts_end]
        Xtr_l.append(Xi)
        Ytr_l.append(Yi)

    X_train = np.concatenate(Xtr_l)
    Y_train_raw = np.concatenate(Ytr_l)
    X_val = Xval
    Y_val_raw = Yval
    X_test, Y_test_raw = make_supervised_xy(test_norm, window_size, TARGET_FEATURE_IDX,
                                            lake_idx, INPUT_FEATURE_IDX)

    # 4. Discard per-station Y normalization, use globally normalized Y directly
    # Chlorophyll-a was already standardized using global mean and variance in step 2
    Y_train = Y_train_raw
    Y_val = Y_val_raw
    Y_test = Y_test_raw

    # To remain compatible with the denormalization formula in downstream networks: pred * per_y_std + per_y_mean
    # We set per_y_mean to 0 and per_y_std to 1 to form a transparent identity mapping
    num_lake_nodes = len(lake_idx)
    per_y_mean = np.zeros(num_lake_nodes, dtype=np.float32)
    per_y_std = np.ones(num_lake_nodes, dtype=np.float32)

    # 5. Store global chl denormalization parameters (for physical quantity calculation)
    global_mean_chl = float(mean[TARGET_FEATURE_IDX, 0])
    global_std_chl = float(std[TARGET_FEATURE_IDX, 0])

    # 6. Convert to Tensor
    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    node_ids = torch.arange(len(stations), dtype=torch.long, device=device)

    info = {
        "stations_order": stations,
        "num_total_nodes": len(stations),
        "lake_node_idx": lake_idx,
        "scaler": {"mean": mean, "std": std},
        "target_feature_idx": TARGET_FEATURE_IDX,
        "times_train": times_train,
        "times_test": times_test,
        "feature_cols": ALL_FEATURE_COLS,
        "per_y_mean": per_y_mean,  # Compatible interface, all 0s
        "per_y_std": per_y_std,  # Compatible interface, all 1s
        "global_mean_chl": global_mean_chl,  # True global mean
        "global_std_chl": global_std_chl,  # True global standard deviation
    }

    print(f">>> Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")
    print(f">>> X: {tuple(X_train.shape)} (Batch, Features, TimeWindow, Nodes)")

    return (to_t(X_train), to_t(Y_train),
            to_t(X_val), to_t(Y_val),
            to_t(X_test), to_t(Y_test),
            node_ids, info)