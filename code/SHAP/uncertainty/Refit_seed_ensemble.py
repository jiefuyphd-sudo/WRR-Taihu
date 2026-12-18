"""
Refit_seed_ensemble.py
Seed-ensemble version of Refit.py for SHAP uncertainty quantification.

Principle: every seed refits a single model on all real data.
Only the random seed varies, which isolates the realization uncertainty of
the trained model and of the GradientExplainer sampling. The dataset,
normalization and Ridge initialization are deterministic, so they are built
ONCE and reused across seeds.

For each seed it saves the same three files as Refit.py, into a separate
folder named by run order:
    {result_dir}/seed_{idx:02d}_{seed}/shap_values_5d.npy
    {result_dir}/seed_{idx:02d}_{seed}/shap_inputs.npy
    {result_dir}/seed_{idx:02d}_{seed}/shap_metadata.json
"""

import os
import argparse
import random
import time
import json
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import Ridge

import shap

from dataloader import (
    csv_to_TFV,
    apply_standard_scaler,
    fit_standard_scaler,
    make_is_lake_vec,
    make_supervised_xy,
    TARGET_FEATURE_IDX,
    INPUT_FEATURE_IDX,
    INPUT_FEATURE_COLS
)
from arch.models import STGCNChebGraphConv


class EarlyStopping:
    def __init__(self, patience=100, verbose=False, mode='min'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.early_stop = False
        self.mode = mode
        self.best = np.inf if mode == 'min' else -np.inf

    def __call__(self, score):
        improved = (score < self.best) if self.mode == 'min' else (score > self.best)
        if improved:
            self.best = score
            self.counter = 0
            return True

        self.counter += 1
        if self.verbose:
            print(f"  [EarlyStopping] counter {self.counter}/{self.patience}")

        if self.counter >= self.patience:
            self.early_stop = True
        return False


def set_env(seed):
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def get_parameters():
    p = argparse.ArgumentParser()

    p.add_argument('--enable_cuda', type=str2bool, default=True)
    # list of seeds to run, in order (default = 10 seeds)
    p.add_argument('--seeds', type=int, nargs='+',
                   default=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51],
                   help='Seeds to run, in order, for the refit ensemble')

    p.add_argument('--train_csv', type=str, default='./data/original_data_processed_train.csv')
    p.add_argument('--test_csv', type=str, default='./data/original_data_processed_test.csv')
    p.add_argument('--adj_csv', type=str, default='./data/c_norm_spatial.csv')

    # output folder for the seed ensemble
    p.add_argument('--result_dir', type=str, default='./results/refit_seed_ensemble')

    p.add_argument('--window_size', type=int, default=6)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=800)
    p.add_argument('--lr', type=float, default=0.002)
    p.add_argument('--lr_skip', type=float, default=0.0001)
    p.add_argument('--weight_decay', type=float, default=1e-3)
    p.add_argument('--gamma', type=float, default=0.8)
    p.add_argument('--patience', type=int, default=100)

    p.add_argument('--embed_dim', type=int, default=16)
    p.add_argument('--Kt', type=int, default=3)
    p.add_argument('--Ks', type=int, default=2)
    p.add_argument('--act_func', type=str, default='glu')
    p.add_argument('--graph_conv_type', type=str, default='cheb_graph_conv')
    p.add_argument('--gso_type', type=str, default='sym_norm_lap')
    p.add_argument('--enable_bias', type=str2bool, default=True)
    p.add_argument('--droprate', type=float, default=0.3)

    p.add_argument('--bg_n', type=int, default=20, help='Background sample count for SHAP')
    p.add_argument('--shap_chunk', type=int, default=32, help='Chunk size for SHAP computation')

    return p.parse_args()


def compute_ridge_init_from_tensors(X_tr, Y_tr, lake_idx):
    """
    X_tr: (B, F, T, N)
    Y_tr: (B, num_lake_nodes)
    lake_idx: global node indices of target lake stations
    """
    B, F, T, N = X_tr.shape
    W = np.zeros((N, F), dtype=np.float32)
    b = np.zeros(N, dtype=np.float32)

    X_last = X_tr[:, :, -1, :].detach().cpu().numpy()
    Y_np = Y_tr.detach().cpu().numpy()

    for j, nidx in enumerate(lake_idx):
        X_j = X_last[:, :, nidx]
        Y_j = Y_np[:, j]
        reg = Ridge(alpha=1.0).fit(X_j, Y_j)
        W[nidx] = reg.coef_.astype(np.float32)
        b[nidx] = float(reg.intercept_)

    return W, b


def train_epoch(model, loader, node_ids, optimizer, crit, lake_idx, device):
    model.train()
    total = 0.0
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        out, _, _ = model(bx, node_ids=node_ids)
        pred = out.view(bx.size(0), -1)[:, lake_idx]
        loss = crit(pred, by)
        loss.backward()
        optimizer.step()
        total += loss.item() * bx.size(0)
    return total / len(loader.dataset)


def build_refit_all_real_bundle(args, device):
    """
    Refit on ALL REAL observations:
    train_csv + test_csv, concatenated in temporal order.
    Normalization is re-fitted on the full real timeline.
    This is deterministic (seed-independent) and built once.
    """
    tfv_tr, stations_order, times_tr = csv_to_TFV(args.train_csv, 'Station_ID')
    tfv_te, _, times_te = csv_to_TFV(args.test_csv, 'Station_ID', stations_order=stations_order)

    tfv_all = np.concatenate([tfv_tr, tfv_te], axis=0)
    times_all = np.concatenate([np.asarray(times_tr), np.asarray(times_te)], axis=0)
    order = np.argsort(times_all)
    tfv_all, times_all = tfv_all[order], times_all[order]
    if not pd.DatetimeIndex(times_all).equals(pd.date_range(times_all[0], periods=len(times_all), freq='MS')):
        raise ValueError("Refitting requires a continuous monthly record with no repeated months.")

    lake_mask = make_is_lake_vec(stations_order).astype(bool)
    mean_all, std_all = fit_standard_scaler([tfv_all], lake_mask=lake_mask)
    tfv_all_norm = apply_standard_scaler(tfv_all, mean_all, std_all)

    lake_node_idx = np.array(
        [i for i, sid in enumerate(stations_order) if 23 <= int(sid) <= 51],
        dtype=int
    )

    X_all, Y_all = make_supervised_xy(
        tfv_all_norm,
        args.window_size,
        TARGET_FEATURE_IDX,
        lake_node_idx,
        INPUT_FEATURE_IDX
    )

    per_y_mean = np.zeros(len(lake_node_idx), dtype=np.float32)
    per_y_std = np.ones(len(lake_node_idx), dtype=np.float32)

    info_refit = {
        "stations_order": stations_order,
        "num_total_nodes": len(stations_order),
        "lake_node_idx": lake_node_idx,
        "scaler": {"mean": mean_all, "std": std_all},
        "target_feature_idx": TARGET_FEATURE_IDX,
        "times_all": times_all,
        "feature_cols": INPUT_FEATURE_COLS,
        "per_y_mean": per_y_mean,
        "per_y_std": per_y_std,
        "global_mean_chl": float(mean_all[TARGET_FEATURE_IDX, 0]),
        "global_std_chl": float(std_all[TARGET_FEATURE_IDX, 0]),
    }

    node_ids_refit = torch.arange(len(stations_order), dtype=torch.long, device=device)
    X_all_t = torch.tensor(X_all, dtype=torch.float32).to(device)
    Y_all_t = torch.tensor(Y_all, dtype=torch.float32).to(device)

    target_times_all = times_all[args.window_size - 1:]

    return X_all_t, Y_all_t, node_ids_refit, info_refit, target_times_all


class SingleNodeSHAPWrapper(torch.nn.Module):
    """
    Wrap model to output ONE scalar for a target station.
    Output is converted back to physical units (ug/L).
    """
    def __init__(self, base_model, node_ids, target_idx, info, local_idx):
        super().__init__()
        self.base_model = base_model
        self.target_idx = target_idx
        self.register_buffer("node_ids_buf", node_ids.clone().detach())

        self.y_std = torch.tensor(info['per_y_std'][local_idx], dtype=torch.float32)
        self.y_mean = torch.tensor(info['per_y_mean'][local_idx], dtype=torch.float32)
        self.g_std = torch.tensor(info['global_std_chl'], dtype=torch.float32)
        self.g_mean = torch.tensor(info['global_mean_chl'], dtype=torch.float32)

    def forward(self, x):
        out, _, _ = self.base_model(x, node_ids=self.node_ids_buf)
        out_flat = out.view(x.size(0), -1)
        pred_normalized = out_flat[:, self.target_idx:self.target_idx + 1]

        pred_gn = pred_normalized * self.y_std + self.y_mean
        pred_physical = pred_gn * self.g_std + self.g_mean
        return pred_physical


def shap_values_in_chunks(explainer, explain_x, chunk_size=32):
    all_sv = []
    n = explain_x.shape[0]

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        x_chunk = explain_x[start:end]
        sv = explainer.shap_values(x_chunk)

        if isinstance(sv, list):
            sv = sv[0]
        sv = np.asarray(sv)

        if sv.ndim == 5 and sv.shape[-1] == 1:
            sv = sv[..., 0]

        all_sv.append(sv)

    return np.concatenate(all_sv, axis=0)


def train_and_explain_one_seed(args, device, seed, shared, ridge_init, save_dir):
    """
    Train a single full-data refit model for one seed and compute SHAP.
    `shared` holds the seed-independent dataset bundle; `ridge_init` the
    deterministic Ridge (W, b) reused across seeds.
    """
    X_all, Y_all, node_ids_refit, info_refit, target_times_all, lake_idx_refit_t = shared
    W_refit, b_refit = ridge_init

    set_env(seed)

    # Fresh DataLoader so the shuffle order depends on this seed
    refit_loader = DataLoader(
        TensorDataset(X_all, Y_all),
        batch_size=args.batch_size,
        shuffle=True
    )

    # Fresh model with seed-dependent initialization
    input_dim_refit = X_all.shape[1]
    blocks_refit = [[input_dim_refit], [48, 24, 48], [48, 48], [1]]
    model_refit = STGCNChebGraphConv(args, blocks_refit, n_vertex=51).to(device)
    model_refit.node_linear_skip.init_from_ridge(W_refit, b_refit)

    skip_params = list(model_refit.node_linear_skip.parameters())
    other_params = [p for n, p in model_refit.named_parameters() if 'node_linear_skip' not in n]

    optimizer = optim.Adam([
        {'params': other_params, 'lr': args.lr},
        {'params': skip_params, 'lr': args.lr_skip}
    ], weight_decay=args.weight_decay)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=args.gamma, patience=30
    )

    stopper = EarlyStopping(patience=args.patience, verbose=True, mode='min')
    crit = nn.SmoothL1Loss(beta=0.5).to(device)

    best_state = None

    print("\n" + "=" * 72)
    print(f"REFIT TRAINING | seed={seed}")
    print("=" * 72)

    for epoch in range(args.epochs):
        t0 = time.time()
        tr_l = train_epoch(model_refit, refit_loader, node_ids_refit, optimizer, crit, lake_idx_refit_t, device)
        scheduler.step(tr_l)
        gate_avg = torch.sigmoid(model_refit.gnn_gate.gate).mean().item()
        print(
            f"[seed {seed}] Epoch {epoch + 1:04d}/{args.epochs} | "
            f"RefitLoss:{tr_l:.4f} | Gate:{gate_avg:.3f} | {time.time() - t0:.1f}s"
        )
        if stopper(tr_l):
            best_state = copy.deepcopy(model_refit.state_dict())
            print(f"  [Best Refit Cached] New lowest train loss: {tr_l:.4f}")
        if stopper.early_stop:
            print(f"  [Refit Early Stop] @ {epoch + 1}  (Best Loss={stopper.best:.4f})")
            break

    if best_state is None:
        best_state = copy.deepcopy(model_refit.state_dict())

    model_refit.load_state_dict(best_state)
    model_refit.eval()

    # ---- SHAP ----
    print("\n" + "=" * 72)
    print(f"FULL-TIMELINE MULTI-TARGET SHAP | seed={seed}")
    print("=" * 72)

    explain_x = X_all
    x_values = explain_x.detach().cpu().numpy()

    lake_target_indices = info_refit['lake_node_idx'].tolist()
    stations_order = [int(s) for s in info_refit['stations_order']]
    lake_station_ids = [stations_order[idx] for idx in lake_target_indices]

    bg_n = min(args.bg_n, X_all.shape[0])
    background = X_all[:bg_n]

    all_shap_values = []
    t_total_start = time.time()

    for i, target_idx in enumerate(lake_target_indices):
        t0 = time.time()
        shap_model = SingleNodeSHAPWrapper(
            model_refit, node_ids_refit, target_idx, info_refit, local_idx=i
        ).to(device)
        shap_model.eval()
        explainer = shap.GradientExplainer(shap_model, background)
        sv = shap_values_in_chunks(explainer, explain_x, chunk_size=args.shap_chunk)
        all_shap_values.append(sv)
        print(f"    [seed {seed}] Station {lake_station_ids[i]} completed in {time.time() - t0:.1f}s")

    shap_values_5d = np.stack(all_shap_values, axis=0)
    print(f">>> [seed {seed}] SHAP 5D Tensor Shape : {shap_values_5d.shape}")
    print(f">>> [seed {seed}] Total SHAP time      : {time.time() - t_total_start:.1f}s")

    # ---- Save three files into this seed's folder ----
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, "shap_values_5d.npy"), shap_values_5d)
    np.save(os.path.join(save_dir, "shap_inputs.npy"), x_values)

    metadata = {
        "mode": "refit_shap_seed_ensemble",
        "seed": int(seed),
        "target_station_ids": lake_station_ids,
        "all_input_station_ids": stations_order,
        "feature_names": INPUT_FEATURE_COLS,
        "window_size": args.window_size,
        "global_mean_chl": float(info_refit['global_mean_chl']),
        "global_std_chl": float(info_refit['global_std_chl']),
        "best_train_loss": float(stopper.best),
        "target_times": [str(t) for t in target_times_all]
    }
    with open(os.path.join(save_dir, "shap_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)

    print(f">>> [seed {seed}] saved to: {save_dir}")
    return float(stopper.best)


if __name__ == "__main__":
    args = get_parameters()

    device = torch.device('cuda' if args.enable_cuda and torch.cuda.is_available() else 'cpu')
    print(f">>> Device: {device}")
    print(f">>> Mode: REFIT_SHAP SEED ENSEMBLE | seeds={args.seeds}")

    os.makedirs(args.result_dir, exist_ok=True)

    # ---------------------------------------------------------
    # Graph structure (seed-independent, built once)
    # ---------------------------------------------------------
    adj = np.array(pd.read_csv(args.adj_csv, header=None).iloc[1:, 1:].values, dtype=np.float32)
    di = np.power(adj.sum(1), -0.5)
    di[np.isinf(di)] = 0.
    snorm = np.diag(di) @ adj @ np.diag(di)
    args.gso = torch.tensor(np.eye(51) - snorm, dtype=torch.float32).to(device)

    # ---------------------------------------------------------
    # Dataset + Ridge init (seed-independent, built once)
    # ---------------------------------------------------------
    print("\n" + "=" * 72)
    print("BUILDING REFIT DATASET FROM ALL REAL OBSERVATIONS (shared across seeds)")
    print("=" * 72)

    X_all, Y_all, node_ids_refit, info_refit, target_times_all = build_refit_all_real_bundle(args, device)
    lake_idx_refit_t = torch.tensor(info_refit['lake_node_idx'], dtype=torch.long).to(device)
    print(f">>> Refit X shape: {tuple(X_all.shape)}")
    print(f">>> Refit Y shape: {tuple(Y_all.shape)}")

    print(">>> Computing Ridge initialization from ALL REAL windows (shared)...")
    W_refit, b_refit = compute_ridge_init_from_tensors(X_all, Y_all, info_refit['lake_node_idx'])

    shared = (X_all, Y_all, node_ids_refit, info_refit, target_times_all, lake_idx_refit_t)
    ridge_init = (W_refit, b_refit)

    # ---------------------------------------------------------
    # Loop over seeds, in order
    # ---------------------------------------------------------
    run_index = []
    for idx, seed in enumerate(args.seeds):
        save_dir = os.path.join(args.result_dir, f"seed_{idx:02d}_{seed}")
        print("\n" + "#" * 72)
        print(f"# SEED RUN {idx + 1}/{len(args.seeds)} | seed={seed} | -> {save_dir}")
        print("#" * 72)
        best_loss = train_and_explain_one_seed(args, device, seed, shared, ridge_init, save_dir)
        run_index.append({"order": idx, "seed": int(seed),
                          "folder": os.path.basename(save_dir),
                          "best_train_loss": best_loss})

    # index of all seed runs at the ensemble root
    with open(os.path.join(args.result_dir, "ensemble_index.json"), "w", encoding="utf-8") as f:
        json.dump({"seeds_in_order": [r["seed"] for r in run_index],
                   "runs": run_index}, f, ensure_ascii=False, indent=4)

    print("\n" + "=" * 72)
    print("DONE | all seeds finished")
    print("=" * 72)
    print(f">>> Ensemble outputs in: {args.result_dir}")
