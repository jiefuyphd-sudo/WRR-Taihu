"""
main.py
"""
import os, argparse, random, time, warnings, json
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import Ridge
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Import functions from internal dataloader
from dataloader import (
    build_dataset_for_gnn_chla_lakes, csv_to_TFV, apply_standard_scaler,
    make_supervised_xy, TARGET_FEATURE_IDX, INPUT_FEATURE_IDX, INPUT_FEATURE_COLS
)
from arch.models import STGCNChebGraphConv


class EarlyStopping:
    """Early stops the training if validation metric doesn't improve after a given patience."""

    def __init__(self, patience=100, verbose=False, mode='max'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.early_stop = False
        self.mode = mode
        self.best = -np.inf if mode == 'max' else np.inf

    def __call__(self, score):
        is_improved = (score > self.best) if self.mode == 'max' else (score < self.best)
        if is_improved:
            self.best = score
            self.counter = 0
            return True
        self.counter += 1
        if self.verbose:
            print(f"  [EarlyStopping] Info: counter {self.counter} out of {self.patience}")
        if self.counter >= self.patience:
            self.early_stop = True
        return False


def set_env(seed):
    """Set random seeds for reproducibility."""
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def str2bool(v):
    """Robustly parse a boolean argument from the command line."""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def get_parameters():
    """Parse command line arguments."""
    p = argparse.ArgumentParser()
    p.add_argument('--enable_cuda', type=str2bool, default=True)
    p.add_argument('--mode', type=str, default='test', choices=['train', 'test'], help='Run mode: train or test')
    p.add_argument('--model_path', type=str, default=None,
                   help='Specify model weight path for testing, leave empty to infer automatically')
    p.add_argument('--use_syn', type=int, default=1, choices=[0, 1],
                   help='Whether to use synthetic data (1: enable, 0: disable for ablation)')

    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--train_csv', type=str, default='./data/original_data_processed_train.csv')
    p.add_argument('--test_csv', type=str, default='./data/original_data_processed_test.csv')
    p.add_argument('--syn_train_csv', type=str, default='./data/synthetic_data_processed_train.csv')
    p.add_argument('--adj_csv', type=str, default='./data/c_norm_spatial.csv')
    p.add_argument('--save_dir', type=str, default='./checkpoints')
    p.add_argument('--result_dir', type=str, default='./results')
    p.add_argument('--window_size', type=int, default=6)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=800)
    p.add_argument('--lr', type=float, default=0.002)
    p.add_argument('--lr_skip', type=float, default=0.0001)
    p.add_argument('--weight_decay', type=float, default=1e-3)
    p.add_argument('--gamma', type=float, default=0.8)
    p.add_argument('--patience', type=int, default=100)
    p.add_argument('--val_ratio', type=float, default=0.15)
    p.add_argument('--embed_dim', type=int, default=16)
    p.add_argument('--Kt', type=int, default=3)
    p.add_argument('--Ks', type=int, default=2)
    p.add_argument('--act_func', type=str, default='glu')
    p.add_argument('--graph_conv_type', type=str, default='cheb_graph_conv')
    p.add_argument('--gso_type', type=str, default='sym_norm_lap')
    p.add_argument('--enable_bias', type=str2bool, default=True)
    p.add_argument('--droprate', type=float, default=0.3)
    return p.parse_args()


def kge(sim, obs):
    """Calculate Kling-Gupta Efficiency (KGE)."""
    if len(obs) < 2: return -9999.0
    r = np.corrcoef(sim, obs)[0, 1]
    if np.isnan(r): r = 0.0
    return 1 - np.sqrt((r - 1) ** 2 +
                       (np.std(sim) / (np.std(obs) + 1e-9) - 1) ** 2 +
                       (np.mean(sim) / (np.mean(obs) + 1e-9) - 1) ** 2)


def station_r2(preds, targets):
    """Calculate R-squared per station."""
    ss_res = np.sum((targets - preds) ** 2, axis=0)
    ss_tot = np.sum((targets - targets.mean(0, keepdims=True)) ** 2, axis=0) + 1e-8
    r2per = 1 - ss_res / ss_tot
    return float(np.mean(r2per)), r2per


def bloom_metrics(preds, targets, threshold=100.0):
    """
    Compute algal bloom outbreak prediction metrics (with rigorous F1-Score
    handling for the extreme case of no blooms).
    """
    pred_bloom = (preds > threshold).astype(int)
    true_bloom = (targets > threshold).astype(int)

    # Compute TP, FP, TN, FN per station
    TP = np.sum((pred_bloom == 1) & (true_bloom == 1), axis=0)
    FP = np.sum((pred_bloom == 1) & (true_bloom == 0), axis=0)
    TN = np.sum((pred_bloom == 0) & (true_bloom == 0), axis=0)
    FN = np.sum((pred_bloom == 0) & (true_bloom == 1), axis=0)

    n_stations = len(TP)
    recall = np.zeros(n_stations)
    precision = np.zeros(n_stations)
    f1_score = np.zeros(n_stations)

    for i in range(n_stations):
        actual_positives = TP[i] + FN[i]
        pred_positives = TP[i] + FP[i]

        if actual_positives == 0 and pred_positives == 0:
            recall[i] = np.nan
            precision[i] = np.nan
            f1_score[i] = np.nan
        elif actual_positives == 0 and pred_positives > 0:
            recall[i] = np.nan
            precision[i] = 0.0
            f1_score[i] = 0.0
        elif actual_positives > 0 and TP[i] == 0:
            recall[i] = 0.0
            precision[i] = 0.0 if pred_positives > 0 else np.nan
            f1_score[i] = 0.0
        else:
            recall[i] = TP[i] / actual_positives
            precision[i] = TP[i] / pred_positives
            f1_score[i] = 2 * (precision[i] * recall[i]) / (precision[i] + recall[i])

    # Compute global-level metrics
    g_TP, g_FP, g_TN, g_FN = np.sum(TP), np.sum(FP), np.sum(TN), np.sum(FN)
    g_recall = g_TP / (g_TP + g_FN) if (g_TP + g_FN) > 0 else np.nan
    g_precision = g_TP / (g_TP + g_FP) if (g_TP + g_FP) > 0 else np.nan

    if np.isnan(g_recall) or np.isnan(g_precision) or (g_recall + g_precision) == 0:
        g_f1 = np.nan if (g_TP + g_FP + g_FN) == 0 else 0.0
    else:
        g_f1 = 2 * (g_precision * g_recall) / (g_precision + g_recall)

    return {
        'station_f1': f1_score,
        'station_recall': recall,
        'station_precision': precision,
        'global_f1': g_f1,
        'global_recall': g_recall,
        'global_precision': g_precision,
        'station_actual_blooms': TP + FN
    }


def compute_ridge_init_from_tensors(X_tr, Y_tr, lake_idx):
    """Compute Ridge regression weights for linear skip connection initialization."""
    B, F, T, N = X_tr.shape
    W = np.zeros((N, F), dtype=np.float32)
    b = np.zeros(N, dtype=np.float32)
    X_last = X_tr[:, :, -1, :].cpu().numpy()
    Y_np = Y_tr.cpu().numpy()
    for j, nidx in enumerate(lake_idx):
        X_j = X_last[:, :, nidx]
        Y_j = Y_np[:, j]
        reg = Ridge(alpha=1.0).fit(X_j, Y_j)
        W[nidx] = reg.coef_.astype(np.float32)
        b[nidx] = float(reg.intercept_)
    return W, b


def train_epoch(model, loader, node_ids, optimizer, crit, lake_idx, device):
    """Train the model for one epoch."""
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


@torch.no_grad()
def evaluate(model, loader, node_ids, lake_idx, info, device, crit=None):
    """Evaluate the model on a given dataset loader."""
    model.eval()
    per_y_mean, per_y_std = info['per_y_mean'], info['per_y_std']
    gchl_mean, gchl_std = info['global_mean_chl'], info['global_std_chl']
    all_fp, all_ft = [], []
    total_loss = 0.0

    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        out, _, _ = model(bx, node_ids=node_ids)
        pred_ps = out.view(bx.size(0), -1)[:, lake_idx]
        if crit: total_loss += crit(pred_ps, by).item() * bx.size(0)

        # Denormalization process
        pred_gn = pred_ps.cpu().numpy() * per_y_std[None, :] + per_y_mean[None, :]
        true_gn = by.cpu().numpy() * per_y_std[None, :] + per_y_mean[None, :]
        pred_ph = pred_gn * gchl_std + gchl_mean
        true_ph = true_gn * gchl_std + gchl_mean
        all_fp.append(np.maximum(pred_ph, 0.0))
        all_ft.append(true_ph)

    avg_loss = total_loss / len(loader.dataset) if crit else 0.0
    fp = np.concatenate(all_fp)
    ft = np.concatenate(all_ft)

    # Standard RMSE
    rmse = float(np.sqrt(np.mean((ft - fp) ** 2)))

    # Calculate global average of station NRMSEs
    station_rmses = np.sqrt(np.mean((ft - fp) ** 2, axis=0))
    station_ranges = np.max(ft, axis=0) - np.min(ft, axis=0) + 1e-8
    nrmse = float(np.mean(station_rmses / station_ranges))

    st_r2, r2per = station_r2(fp, ft)

    # Also compute the F1-Score of the current set at each evaluation
    f1_dict = bloom_metrics(fp, ft, threshold=100.0)
    g_f1 = f1_dict['global_f1']
    if np.isnan(g_f1):
        g_f1 = 0.0  # Guard against errors when there are no positive samples

    return avg_loss, rmse, nrmse, st_r2, g_f1, fp, ft


def plot_curve(history, path):
    """Plot training and validation learning curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history['epoch'], history['train_loss'], label='Train')
    ax1.plot(history['epoch'], history['val_loss'], label='Val', alpha=0.8)
    ax1.set_title('Loss Curve')
    ax1.legend()
    ax1.grid(alpha=0.4)
    ax2.plot(history['epoch'], history['val_rmse'], 'r', label='RMSE')
    ax2.plot(history['epoch'], history['val_nrmse'], 'm', label='NRMSE', alpha=0.6)
    ax3 = ax2.twinx()
    ax3.plot(history['epoch'], history['val_r2'], 'g', label='StR2')
    ax3.plot(history['epoch'], history['val_f1'], 'b', label='F1-Score', alpha=0.7)  # F1 plotted on the secondary axis
    ax3.axhline(0.3, color='g', linestyle='--', alpha=0.5)
    ax3.axhline(0.5, color='g', linestyle=':', alpha=0.3)
    ax2.set_title('Validation Metrics')
    ax2.legend(loc='upper left')
    ax3.legend(loc='upper right')
    fig.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


if __name__ == "__main__":
    args = get_parameters()
    set_env(args.seed)
    device = torch.device('cuda' if args.enable_cuda and torch.cuda.is_available() else 'cpu')
    print(f">>> Device: {device} | Mode: {args.mode.upper()}")

    folder_name = "with_syn" if args.use_syn == 1 else "no_syn"
    args.save_dir = os.path.join(args.save_dir, folder_name)
    args.result_dir = os.path.join(args.result_dir, folder_name)

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.result_dir, exist_ok=True)

    syn_csv_path = args.syn_train_csv if args.use_syn == 1 else ""

    if args.use_syn == 0:
        print("\n" + "-" * 50)
        print(f"[Data Ablation] Synthetic data disabled. Results saved to: {args.result_dir}")
        print("-" * 50 + "\n")
    else:
        print("\n" + "-" * 50)
        print(f"[Full Mode] Synthetic data enabled. Results saved to: {args.result_dir}")
        print("-" * 50 + "\n")

    if args.model_path is not None:
        path_best = args.model_path
    else:
        path_best = os.path.join(args.save_dir, 'model_best.pth')

    # Load Data
    X_tr, Y_tr, X_val, Y_val, X_te, Y_te, node_ids, info = build_dataset_for_gnn_chla_lakes(
        args.train_csv, syn_csv_path, args.test_csv,
        args.window_size, str(device), val_ratio=args.val_ratio)

    tr_loader = DataLoader(TensorDataset(X_tr, Y_tr), args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, Y_val), args.batch_size, shuffle=False)
    te_loader = DataLoader(TensorDataset(X_te, Y_te), args.batch_size, shuffle=False)

    lake_idx_t = torch.tensor(info['lake_node_idx'], dtype=torch.long).to(device)

    # Initialize Model & Graph Structure
    input_dim = X_tr.shape[1]
    blocks = [[input_dim], [48, 24, 48], [48, 48], [1]]

    adj = np.array(pd.read_csv(args.adj_csv, header=None).iloc[1:, 1:].values, dtype=np.float32)
    n_vertex = adj.shape[0]
    di = np.power(adj.sum(1), -0.5)
    di[np.isinf(di)] = 0.
    snorm = np.diag(di) @ adj @ np.diag(di)
    args.gso = torch.tensor(np.eye(n_vertex) - snorm, dtype=torch.float32).to(device)

    model = STGCNChebGraphConv(args, blocks, n_vertex=n_vertex).to(device)

    print(">>> Dynamically calculating Ridge weights from pure real data...")
    ori_TFV, _, _ = csv_to_TFV(args.train_csv, 'Station_ID', stations_order=info['stations_order'])
    ori_norm = apply_standard_scaler(ori_TFV, info['scaler']['mean'], info['scaler']['std'])
    X_ori_pure, Y_ori_pure_raw = make_supervised_xy(ori_norm, args.window_size, TARGET_FEATURE_IDX,
                                                    info['lake_node_idx'], INPUT_FEATURE_IDX)
    vs_pure = int(len(X_ori_pure) * args.val_ratio)
    ts_end_pure = len(X_ori_pure) - vs_pure
    X_tr_pure = torch.tensor(X_ori_pure[:ts_end_pure], dtype=torch.float32).to(device)
    Y_tr_pure_raw = Y_ori_pure_raw[:ts_end_pure]
    Y_tr_pure = torch.tensor((Y_tr_pure_raw - info['per_y_mean'][None, :]) / info['per_y_std'][None, :],
                             dtype=torch.float32).to(device)

    W_np, b_np = compute_ridge_init_from_tensors(X_tr_pure, Y_tr_pure, info['lake_node_idx'])
    model.node_linear_skip.init_from_ridge(W_np, b_np)

    # =========================
    # Training Workflow
    # =========================
    if args.mode == 'train':
        with torch.no_grad():
            vl0, r0, nr0, r2_0, f1_0, _, _ = evaluate(model, val_loader, node_ids, lake_idx_t, info, device)
            tl0, rt0, nrt0, r2_t0, f1_t0, _, _ = evaluate(model, te_loader, node_ids, lake_idx_t, info, device)
        print(f">>> [Hybrid Init] Test RMSE={rt0:.2f} NRMSE={nrt0:.4f} StR2={r2_t0:.4f} F1={f1_t0:.4f}")

        skip_params = list(model.node_linear_skip.parameters())
        other_params = [p for n, p in model.named_parameters() if 'node_linear_skip' not in n]
        optimizer = optim.Adam([
            {'params': other_params, 'lr': args.lr},
            {'params': skip_params, 'lr': args.lr_skip}
        ], weight_decay=args.weight_decay)

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=args.gamma, patience=30)

        stopper = EarlyStopping(patience=args.patience, verbose=True, mode='max')
        crit = nn.SmoothL1Loss(beta=0.5).to(device)

        # Add val_f1 to the history dictionary
        history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'val_rmse': [], 'val_nrmse': [], 'val_r2': [],
                   'val_f1': []}

        print(f"\n>>> Training started  dropout={args.droprate}  lr={args.lr}/skip={args.lr_skip}")
        for epoch in range(args.epochs):
            t0 = time.time()
            tr_l = train_epoch(model, tr_loader, node_ids, optimizer, crit, lake_idx_t, device)

            # Accept the f1_v return value
            vl, rmse_v, nrmse_v, st_r2_v, f1_v, _, _ = evaluate(model, val_loader, node_ids, lake_idx_t, info, device,
                                                                crit=crit)

            history['epoch'].append(epoch + 1)
            history['train_loss'].append(tr_l)
            history['val_loss'].append(vl)
            history['val_rmse'].append(rmse_v)
            history['val_nrmse'].append(nrmse_v)
            history['val_r2'].append(st_r2_v)
            history['val_f1'].append(f1_v)  # Record F1-Score
            scheduler.step(vl)

            gate_avg = torch.sigmoid(model.gnn_gate.gate).mean().item()
            # Print F1 to the console
            print(
                f"Epoch {epoch + 1:04d}/{args.epochs} | Loss:{tr_l:.4f} | ValLoss:{vl:.4f} | RMSE:{rmse_v:.2f} | StR2:{st_r2_v:.4f} | F1:{f1_v:.4f} | Gate:{gate_avg:.3f} | {time.time() - t0:.1f}s")

            if stopper(st_r2_v):
                torch.save(model.state_dict(), path_best)
                print(f"  [Best Saved] New highest Val R2: {st_r2_v:.4f}")
            if stopper.early_stop:
                print(f"  [Early Stop] @ {epoch + 1}  (Best Val R2={stopper.best:.4f})")
                break
        pd.DataFrame(history).to_csv(os.path.join(args.save_dir, 'training_history.csv'), index=False)
        plot_curve(history, os.path.join(args.save_dir, 'learning_curve.png'))
    else:
        print(f"\n>>> [Mode Switch] Training skipped, loading {path_best} for testing.")

    # =========================
    # Evaluation
    # =========================
    print("\n" + "=" * 65)
    print(f"TEST SET DETAILED EVALUATION ({folder_name})")
    print("=" * 65)

    model.load_state_dict(torch.load(path_best, map_location=device))
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    model.eval()

    # 1. Evaluate full model (Hybrid)
    _, _, _, st_r2_te, _, fp_hybrid, ft = evaluate(model, te_loader, node_ids, lake_idx_t, info, device)
    _, r2_h_per = station_r2(fp_hybrid, ft)
    rmse_h_per = np.sqrt(np.mean((fp_hybrid - ft) ** 2, axis=0))
    range_ft_per = np.max(ft, axis=0) - np.min(ft, axis=0) + 1e-8
    nrmse_h_per = rmse_h_per / range_ft_per
    kge_h_per = np.array([kge(fp_hybrid[:, i], ft[:, i]) for i in range(fp_hybrid.shape[1])])

    # Compute algal bloom outbreak prediction metrics for Hybrid
    bloom_results_hybrid = bloom_metrics(fp_hybrid, ft, threshold=100.0)

    # 2. Extract pure Ridge baseline
    print(">>> Extracting multi-metric ablation baseline (Ridge Base)...")
    with torch.no_grad():
        all_fp_ridge = []
        for bx, _ in te_loader:
            bx = bx.to(device)
            ridge_out = model.node_linear_skip(bx)
            pred_ps = ridge_out.view(bx.size(0), -1)[:, lake_idx_t]
            pred_gn = pred_ps.cpu().numpy() * info['per_y_std'][None, :] + info['per_y_mean'][None, :]
            pred_ph = pred_gn * info['global_std_chl'] + info['global_mean_chl']
            all_fp_ridge.append(np.maximum(pred_ph, 0.0))
        fp_ridge = np.concatenate(all_fp_ridge)

    _, r2_r_per = station_r2(fp_ridge, ft)
    rmse_r_per = np.sqrt(np.mean((fp_ridge - ft) ** 2, axis=0))
    nrmse_r_per = rmse_r_per / range_ft_per
    kge_r_per = np.array([kge(fp_ridge[:, i], ft[:, i]) for i in range(fp_ridge.shape[1])])

    # Compute algal bloom outbreak prediction metrics for Ridge
    bloom_results_ridge = bloom_metrics(fp_ridge, ft, threshold=100.0)

    # 3. Summarize Mean and Median statistics
    # Extract and compute the mean/median of F1 (use np.nanmean to ignore NaN stations with no blooms)
    f1_h_per = bloom_results_hybrid['station_f1']
    f1_r_per = bloom_results_ridge['station_f1']

    m_f1_h = np.nanmean(f1_h_per)
    m_f1_r = np.nanmean(f1_r_per)
    md_f1_h = np.nanmedian(f1_h_per)
    md_f1_r = np.nanmedian(f1_r_per)

    m_r2_h, m_rmse_h, m_nrmse_h, m_kge_h = np.mean(r2_h_per), np.mean(rmse_h_per), np.mean(nrmse_h_per), np.mean(
        kge_h_per)
    m_r2_r, m_rmse_r, m_nrmse_r, m_kge_r = np.mean(r2_r_per), np.mean(rmse_r_per), np.mean(nrmse_r_per), np.mean(
        kge_r_per)

    md_r2_h, md_rmse_h, md_nrmse_h, md_kge_h = np.median(r2_h_per), np.median(rmse_h_per), np.median(
        nrmse_h_per), np.median(kge_h_per)
    md_r2_r, md_rmse_r, md_nrmse_r, md_kge_r = np.median(r2_r_per), np.median(rmse_r_per), np.median(
        nrmse_r_per), np.median(kge_r_per)


    # 4. Calculate improvement percentages (%)
    def imp_pct(h, r, lower_better=False):
        if np.isnan(h) or np.isnan(r): return "     NaN"  # Safe formatting for NaN
        pct = (r - h) / (abs(r) + 1e-8) * 100 if lower_better else (h - r) / (abs(r) + 1e-8) * 100
        return f"{pct:>+8.2f}%"


    print(f"\n[Performance Summary (Station Statistics)]")
    # Add F1-Score to the global statistics print block
    print(
        f"  Hybrid Model -> Mean   [R2: {m_r2_h:.4f}, RMSE: {m_rmse_h:.4f}, NRMSE: {m_nrmse_h:.4f}, KGE: {m_kge_h:.4f}, F1: {m_f1_h:.4f}]")
    print(
        f"               -> Median [R2: {md_r2_h:.4f}, RMSE: {md_rmse_h:.4f}, NRMSE: {md_nrmse_h:.4f}, KGE: {md_kge_h:.4f}, F1: {md_f1_h:.4f}]")
    print(
        f"  Ridge Base   -> Mean   [R2: {m_r2_r:.4f}, RMSE: {m_rmse_r:.4f}, NRMSE: {m_nrmse_r:.4f}, KGE: {m_kge_r:.4f}, F1: {m_f1_r:.4f}]")
    print(
        f"               -> Median [R2: {md_r2_r:.4f}, RMSE: {md_rmse_r:.4f}, NRMSE: {md_nrmse_r:.4f}, KGE: {md_kge_r:.4f}, F1: {md_f1_r:.4f}]")
    print(f"  --------------------------------------------------------------")
    print(
        f"  Improve% (Mean)   -> R2: {imp_pct(m_r2_h, m_r2_r)}, RMSE: {imp_pct(m_rmse_h, m_rmse_r, True)}, NRMSE: {imp_pct(m_nrmse_h, m_nrmse_r, True)}, F1: {imp_pct(m_f1_h, m_f1_r)}")
    print(
        f"  Improve% (Median) -> R2: {imp_pct(md_r2_h, md_r2_r)}, RMSE: {imp_pct(md_rmse_h, md_rmse_r, True)}, NRMSE: {imp_pct(md_nrmse_h, md_nrmse_r, True)}, F1: {imp_pct(md_f1_h, md_f1_r)}")

    print(f"\n[Algal Bloom Outbreak Prediction (>100 ug/L)]")
    if np.isnan(bloom_results_hybrid['global_f1']):
        print(f"  Global F1-Score:     NaN (no bloom data)")
    else:
        print(f"  Global F1-Score:     {bloom_results_hybrid['global_f1'] * 100:.2f}%")
    print(f"  Global Recall:       {bloom_results_hybrid['global_recall'] * 100:.2f}%" if not np.isnan(
        bloom_results_hybrid['global_recall']) else "  Global Recall:       NaN")
    print(f"  Global Precision:    {bloom_results_hybrid['global_precision'] * 100:.2f}%" if not np.isnan(
        bloom_results_hybrid['global_precision']) else "  Global Precision:    NaN")

    gate_final = torch.sigmoid(model.gnn_gate.gate).detach().squeeze().cpu().numpy()
    with torch.no_grad():
        dummy_bx = next(iter(te_loader))[0].to(device)
        model_outs = model(dummy_bx, return_attention=True, node_ids=node_ids)
        A_adp = model_outs[1].cpu().numpy()
        np.save(os.path.join(args.result_dir, 'adaptive_graph_matrix.npy'), A_adp)

    print("\n>>> Plotting full time-series comparison...")
    ori_TFV, stations, times_train = csv_to_TFV(args.train_csv, 'Station_ID')
    ori_norm = apply_standard_scaler(ori_TFV, info['scaler']['mean'], info['scaler']['std'])
    X_ori_pure, Y_ori_pure_raw = make_supervised_xy(ori_norm, args.window_size, TARGET_FEATURE_IDX,
                                                    info['lake_node_idx'], INPUT_FEATURE_IDX)
    vs_p = int(len(X_ori_pure) * args.val_ratio)
    ts_e_p = len(X_ori_pure) - vs_p
    X_tr_p, Y_tr_p_raw = X_ori_pure[:ts_e_p], Y_ori_pure_raw[:ts_e_p]
    X_va_p, Y_va_p_raw = X_ori_pure[ts_e_p:], Y_ori_pure_raw[ts_e_p:]


    def psn(Y):
        return (Y - info['per_y_mean'][None, :]) / info['per_y_std'][None, :]


    Y_tr_p, Y_va_p = psn(Y_tr_p_raw), psn(Y_va_p_raw)
    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    tr_p_loader = DataLoader(TensorDataset(to_t(X_tr_p), to_t(Y_tr_p)), args.batch_size, shuffle=False)
    va_p_loader = DataLoader(TensorDataset(to_t(X_va_p), to_t(Y_va_p)), args.batch_size, shuffle=False)
    _, _, _, _, _, fp_tr_p, ft_tr_p = evaluate(model, tr_p_loader, node_ids, lake_idx_t, info, device)
    _, _, _, _, _, fp_va_p, ft_va_p = evaluate(model, va_p_loader, node_ids, lake_idx_t, info, device)

    lake_node_idx = info['lake_node_idx']
    rows = []

    # Adjust the print header to show F1_Imp%
    print(f"{'Station':>7} | {'Hybrid_R2':>9} | {'R2_Imp%':>9} | {'RMSE_Imp%':>9} | {'F1_Imp%':>9} | {'Gate':>6}")
    print("-" * 95)

    for i in range(len(lake_node_idx)):
        n_idx = lake_node_idx[i]
        sid = int(info['stations_order'][n_idx])

        m = {
            'Station_ID': sid,
            'Hybrid_R2': float(r2_h_per[i]), 'Ridge_R2': float(r2_r_per[i]),
            'Hybrid_RMSE': float(rmse_h_per[i]), 'Ridge_RMSE': float(rmse_r_per[i]),
            'Hybrid_NRMSE': float(nrmse_h_per[i]), 'Ridge_NRMSE': float(nrmse_r_per[i]),
            'Hybrid_KGE': float(kge_h_per[i]), 'Ridge_KGE': float(kge_r_per[i]),
            'Gate': float(gate_final[n_idx]),

            # CSV includes the full comparison data of Hybrid_F1 and Ridge_F1
            'Bloom_Actual_Count': int(bloom_results_hybrid['station_actual_blooms'][i]),
            'Hybrid_F1': float(f1_h_per[i]),
            'Ridge_F1': float(f1_r_per[i]),
            'Hybrid_Recall': float(bloom_results_hybrid['station_recall'][i]),
            'Hybrid_Precision': float(bloom_results_hybrid['station_precision'][i])
        }

        m['R2_Imp%'] = imp_pct(m['Hybrid_R2'], m['Ridge_R2']).strip()
        m['RMSE_Imp%'] = imp_pct(m['Hybrid_RMSE'], m['Ridge_RMSE'], True).strip()
        m['NRMSE_Imp%'] = imp_pct(m['Hybrid_NRMSE'], m['Ridge_NRMSE'], True).strip()
        m['KGE_Imp%'] = imp_pct(m['Hybrid_KGE'], m['Ridge_KGE']).strip()
        m['F1_Imp%'] = imp_pct(m['Hybrid_F1'], m['Ridge_F1']).strip()  # F1 improvement percentage

        rows.append(m)

        # Plot Settings (Adhere to Academic Journal Standards)
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.figure(figsize=(7, 3))
        full_true = np.concatenate([ft_tr_p[:, i], ft_va_p[:, i], ft[:, i]])
        x_tr, x_va, x_te = np.arange(len(ft_tr_p)), np.arange(len(ft_tr_p), len(ft_tr_p) + len(ft_va_p)), np.arange(
            len(ft_tr_p) + len(ft_va_p), len(full_true))
        plt.plot(np.arange(len(full_true)), full_true, label='Observed', color='lightgrey', linewidth=1.5)
        plt.plot(x_tr, fp_tr_p[:, i], label='Train Pred', color='steelblue', alpha=0.8, linewidth=1)
        plt.plot(x_va, fp_va_p[:, i], label='Val Pred', color='darkorange', alpha=0.8, linewidth=1)
        plt.plot(x_te, fp_hybrid[:, i], label='Test Pred', color='firebrick', alpha=0.8, linewidth=1)
        plt.axvline(x=len(x_tr), color='black', linestyle='--', alpha=0.5)
        plt.axvline(x=len(x_tr) + len(x_va), color='black', linestyle='--', alpha=0.5)

        # Mark the bloom threshold line on the plot
        plt.axhline(y=100.0, color='red', linestyle='-.', alpha=0.6, label='Bloom Threshold')

        #m_text = (f"R\u00B2={m['Hybrid_R2']:.2f}, KGE={m['Hybrid_KGE']:.2f}, F1={m['Hybrid_F1']:.2f}")

        # Adaptive textbox and legend placements
        if sid in [25, 30, 45]:
            text_x = 0.99
            text_align = 'right'
            legend_pos = 'upper right'
        else:
            text_x = 0.01
            text_align = 'left'
            legend_pos = 'upper left'

        #plt.text(text_x, 0.73, m_text, transform=plt.gca().transAxes, fontsize=11,
        #         verticalalignment='top', horizontalalignment=text_align)
        plt.title(f'Chl-a Prediction Performance (Station {sid})', fontsize=12)
        plt.ylabel('Chl-a (μg/L)', fontsize=12)
        plt.xlabel('Time Step (month)', fontsize=12)
        plt.tick_params(axis='both', which='major', labelsize=12)
        # plt.legend(
        #     loc=legend_pos,
        #     ncol=2,
        #     fontsize=11,
        #     framealpha=0.8,
        #     labelspacing=0.3,
        #     columnspacing=0.8,
        #     borderpad=0.3,
        #     handlelength=1.5,
        #     frameon=False
        # )
        plt.tight_layout()
        plt.savefig(os.path.join(args.result_dir, f'Station_{sid}_TimeSeries.png'), dpi=500)
        plt.close()

        # Print improvement percentages aligned by column width (NaN is printed as-is, without breaking layout)
        print(
            f"  ID:{sid:>3} | {m['Hybrid_R2']:>9.4f} | {m['R2_Imp%']:>9} | {m['RMSE_Imp%']:>9} | {m['F1_Imp%']:>9} | {m['Gate']:.4f}")

    # Dynamically generate the saved CSV filename based on the synthetic data flag
    csv_filename = 'Hybrid_synthetic.csv' if args.use_syn == 1 else 'Hybrid_no_synthetic.csv'

    pd.DataFrame(rows).to_csv(os.path.join(args.result_dir, csv_filename), index=False)

    print("=" * 95)
    print(f">>> Reports generated! Check {args.result_dir} for {csv_filename}")