"""
SHAP_uncertainty_analysis.py

Post-hoc uncertainty analysis for the seed-ensemble SHAP results produced by
Refit_seed_ensemble.py. Pure numpy / pandas / matplotlib, no GPU, no SHAP.

Across fitted seeds, summarize net importance (Figure S9c), seasonal
variable ranks (Table S9), external source ranks (Table S10) and the
source contributions pooled over all prediction months (Figure S10).
See Texts S3 and S4 for the difference between net and absolute importance.

Outputs CSV tables and two error-bar figures into --out_dir.
"""

import os
import re
import json
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==============================================================================
# Station sets in Table S1 and seasons in Figure 3
# ==============================================================================
lake_zones = {
    "Lake_A": [25, 26],
    "Lake_B": [45, 46, 47, 48],
    "Lake_C": [51],
    "Lake_D": [49],
    "Lake_E": [31, 28, 33, 42],
    "Lake_F": [24, 37, 30, 40],
    "Lake_G": [38],
    "Lake_H": [32, 27, 39, 41, 43, 34, 44],
}
river_zones = {
    "River_A": [16, 21, 22, 11, 13, 5],
    "River_B": [8, 12, 1, 6, 20],
    "River_C": [4, 14],
    "River_D": [9, 19],
    "River_E": [3],
    "River_F": [15, 10, 7],
    "River_G": [2, 17, 18],
}
season_months = {
    "Dry Season": [12, 1, 2],
    "Wet Season": [6, 7, 8, 9],
    "Normal Season": [3, 4, 5, 10, 11],
}
season_year_start = 2007
season_year_end = 2025

feature_translation = {
    "WT": "WT",
    "pH": "pH",
    "DO": "DO",
    "CODMn": "CODMn",
    "NH3-N": "NH3-N",
    "TP": "TP",
    "TN": "TN",
    "Chl-a": "Chl-a",
    "Inflow": "Inflow",
    "Outflow": "Outflow",
}
invalid_features = ["Is Lake", "Month (Sin)", "Month (Cos)", "is_lake", "month_sin", "month_cos"]

all_lake_nodes_defined = sorted({sid for g in lake_zones.values() for sid in g})
all_river_nodes_defined = sorted({sid for g in river_zones.values() for sid in g})
defined_target_ids = sorted({sid for g in lake_zones.values() for sid in g})
defined_source_ids = sorted(set(all_lake_nodes_defined) | set(all_river_nodes_defined))


# ==============================================================================
# Load and filter a single fit
# ==============================================================================
def load_seed(seed_dir):
    """Return filtered shap tensor, feature names, node lists, season masks."""
    sv = np.load(os.path.join(seed_dir, "shap_values_5d.npy"))
    with open(os.path.join(seed_dir, "shap_metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    target_nodes = list(meta["target_station_ids"])
    all_nodes = list(meta["all_input_station_ids"])
    raw_feature_names = meta["feature_names"]

    # transpose if source axis got placed last differently (same guard as main)
    if sv.shape[-1] == len(target_nodes):
        sv = np.transpose(sv, (4, 0, 1, 2, 3))
    # expected shape: (target_nodes, samples, features, lag, source_nodes)

    # feature filtering
    feat_named = [feature_translation.get(f, f) for f in raw_feature_names]
    keep_f = [i for i, f in enumerate(feat_named) if f not in invalid_features]
    feature_names = [feat_named[i] for i in keep_f]
    sv = sv[:, :, keep_f, :, :]

    # hard node filtering (keep only classified nodes)
    keep_t = [i for i, sid in enumerate(target_nodes) if sid in defined_target_ids]
    keep_s = [i for i, sid in enumerate(all_nodes) if sid in defined_source_ids]
    sv = sv[keep_t][:, :, :, :, keep_s]
    target_nodes = [target_nodes[i] for i in keep_t]
    all_nodes = [all_nodes[i] for i in keep_s]

    river_source_node_idx = [all_nodes.index(sid) for sid in all_river_nodes_defined if sid in all_nodes]

    # season masks from target_times
    season_masks = None
    tt = meta.get("target_times", None)
    if tt is not None and len(tt) == sv.shape[1]:
        dt = pd.to_datetime(pd.Index(tt), errors="coerce")
        if not pd.isna(dt).all():
            mo = dt.month
            yr = dt.year
            ymask = (yr >= season_year_start) & (yr <= season_year_end)
            season_masks = {
                s: (~pd.isna(dt)) & ymask & np.isin(mo, months)
                for s, months in season_months.items()
            }
    return sv, feature_names, target_nodes, all_nodes, river_source_node_idx, season_masks


# ==============================================================================
# Four calibers, computed for one seed
# ==============================================================================
def caliber_wholelake(sv, feature_names):
    """Figure S9c: signed cross-station average per (sample, feature)."""
    g2d = sv.mean(axis=0).mean(axis=(2, 3))            # (samples, feats)  SIGNED
    signed_mean = g2d.mean(axis=0)                     # per feature
    abs_imp = np.abs(g2d).mean(axis=0)                 # ranking metric (summary_plot)
    return signed_mean, abs_imp


def caliber_zone_season_top(sv, feature_names, target_nodes, season_masks):
    """Figure 3b-d: per zone, per season, mean |SHAP| per feature."""
    rows = []  # (zone, season, feature, importance)
    if season_masks is None:
        return rows
    for zone, zids in lake_zones.items():
        t_idx = [target_nodes.index(sid) for sid in zids if sid in target_nodes]
        if not t_idx:
            continue
        for season, mask in season_masks.items():
            mask = np.asarray(mask)
            if mask.sum() == 0:
                continue
            imp = np.abs(sv[t_idx][:, mask, :, :, :]).mean(axis=(0, 1, 3, 4))
            for fi, fname in enumerate(feature_names):
                rows.append((zone, season, fname, float(imp[fi])))
    return rows


def caliber_zone_node(sv, target_nodes, all_nodes, river_source_node_idx):
    """Figure 4 + Figure S10: per zone node importance (mean |SHAP| per source)."""
    top5_rows = []          # (zone, station_id, contribution)
    three_src_rows = []     # (zone, local_pct, other_pct, river_pct)
    for zone, zids in lake_zones.items():
        t_idx = [target_nodes.index(sid) for sid in zids if sid in target_nodes]
        if not t_idx:
            continue
        zone_mean_abs = np.abs(sv[t_idx]).mean(axis=(0, 1))   # (feat, lag, source)
        node_imp = zone_mean_abs.mean(axis=(0, 1))            # per source node

        # Figure 4: top-5 external sources (exclude own-zone stations)
        df = pd.DataFrame({"sid": all_nodes, "c": node_imp})
        ext = df[~df["sid"].isin(zids)].sort_values("c", ascending=False).head(5)
        for sid, c in zip(ext["sid"], ext["c"]):
            top5_rows.append((zone, int(sid), float(c)))

        # Figure S10: three-source shares
        local_ids = [s for s in zids if s in all_lake_nodes_defined]
        other_ids = [s for s in all_lake_nodes_defined if s not in zids]
        li = [all_nodes.index(s) for s in local_ids if s in all_nodes]
        oi = [all_nodes.index(s) for s in other_ids if s in all_nodes]
        lt = node_imp[li].sum() if li else 0.0
        ot = node_imp[oi].sum() if oi else 0.0
        rt = node_imp[river_source_node_idx].sum() if river_source_node_idx else 0.0
        tot = lt + ot + rt
        if tot > 0:
            three_src_rows.append((zone, lt / tot * 100, ot / tot * 100, rt / tot * 100))
        else:
            three_src_rows.append((zone, 0.0, 0.0, 0.0))
    return top5_rows, three_src_rows


# ==============================================================================
# Main: loop seeds, aggregate across seeds
# ==============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble_dir", type=str,
                    default="./results/refit_seed_ensemble")
    ap.add_argument("--out_dir", type=str,
                    default="./results/shap_uncertainty")
    ap.add_argument("--topk_feat", type=int, default=3)
    ap.add_argument("--topk_node", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    seed_dirs = sorted(
        d for d in glob.glob(os.path.join(args.ensemble_dir, "seed_*"))
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "shap_values_5d.npy"))
    )
    if not seed_dirs:
        raise SystemExit(f"No seed folders with shap_values_5d.npy under {args.ensemble_dir}")
    print(f">>> Found {len(seed_dirs)} seed folders")

    wl_signed, wl_abs = [], []         # list per seed of per-feature arrays
    zs_rows_all = []                   # long records across seeds
    top5_rows_all = []
    three_src_all = []
    feature_names_ref = None

    for sd in seed_dirs:
        seed_tag = os.path.basename(sd)
        sv, fnames, tnodes, anodes, river_idx, smasks = load_seed(sd)
        if feature_names_ref is None:
            feature_names_ref = fnames
        assert fnames == feature_names_ref, f"feature order mismatch in {seed_tag}"

        s_mean, a_imp = caliber_wholelake(sv, fnames)
        wl_signed.append(s_mean)
        wl_abs.append(a_imp)

        for (z, se, f, imp) in caliber_zone_season_top(sv, fnames, tnodes, smasks):
            zs_rows_all.append({"seed": seed_tag, "zone": z, "season": se,
                                "feature": f, "importance": imp})

        top5_rows, three_rows = caliber_zone_node(sv, tnodes, anodes, river_idx)
        for (z, sid, c) in top5_rows:
            top5_rows_all.append({"seed": seed_tag, "zone": z, "station_id": sid,
                                  "contribution": c})
        for (z, lp, op, rp) in three_rows:
            three_src_all.append({"seed": seed_tag, "zone": z,
                                  "local_pct": lp, "other_pct": op, "river_pct": rp})
        print(f"    processed {seed_tag}")

    n_seed = len(seed_dirs)
    fn = feature_names_ref

    # ---- 1. Whole-lake importance: mean +/- std + rank stability ----
    wl_abs = np.array(wl_abs)        # (n_seed, n_feat)
    wl_signed = np.array(wl_signed)
    # per-seed rank (1 = most important by abs_imp)
    ranks = np.empty_like(wl_abs, dtype=int)
    for i in range(n_seed):
        order = np.argsort(-wl_abs[i])
        r = np.empty(len(fn), dtype=int)
        r[order] = np.arange(1, len(fn) + 1)
        ranks[i] = r
    _mean = wl_abs.mean(0)
    _std = wl_abs.std(0, ddof=1) if n_seed > 1 else np.zeros_like(_mean)
    df_wl = pd.DataFrame({
        "feature": fn,
        "abs_imp_mean": _mean,
        "abs_imp_std": _std,
        "CV": np.where(_mean > 0, _std / _mean, np.nan),     # coeff. of variation
        "signed_mean": wl_signed.mean(0),
        "signed_std": wl_signed.std(0, ddof=1) if n_seed > 1 else 0.0,
        "rank_min": ranks.min(0),
        "rank_median": np.median(ranks, 0),
        "rank_max": ranks.max(0),
        "freq_top3": (ranks <= 3).sum(0),
    }).sort_values("abs_imp_mean", ascending=False)
    df_wl["freq_top3"] = df_wl["freq_top3"].astype(str) + f"/{n_seed}"
    df_wl.to_csv(os.path.join(args.out_dir, "S_wholelake_importance.csv"),
                 index=False, encoding="utf-8-sig")

    # ---- overall ranking-concordance indices across seeds ----
    # Kendall's W (coefficient of concordance), ranks shape (n_seed, n_feat)
    m = len(fn)
    Rj = ranks.sum(axis=0).astype(float)          # rank-sum per feature
    S = ((Rj - Rj.mean()) ** 2).sum()
    kendall_w = (12.0 * S) / (n_seed ** 2 * (m ** 3 - m)) if n_seed > 1 else np.nan
    # mean pairwise Spearman rho between seed importance vectors
    from scipy.stats import spearmanr
    rhos = []
    for i in range(n_seed):
        for j in range(i + 1, n_seed):
            rhos.append(spearmanr(wl_abs[i], wl_abs[j]).correlation)
    rho_mean = float(np.mean(rhos)) if rhos else np.nan
    rho_std = float(np.std(rhos, ddof=1)) if len(rhos) > 1 else np.nan
    pd.DataFrame([{
        "n_seeds": n_seed,
        "n_features": m,
        "kendall_W": kendall_w,
        "mean_pairwise_spearman": rho_mean,
        "spearman_std": rho_std,
        "mean_CV_top3": float(np.nanmean(df_wl["CV"].values[:3])),
        "mean_CV_all": float(np.nanmean(df_wl["CV"].values)),
    }]).to_csv(os.path.join(args.out_dir, "S_ranking_robustness_indices.csv"),
               index=False, encoding="utf-8-sig")
    print(f"    Kendall's W = {kendall_w:.4f} | mean pairwise Spearman rho = {rho_mean:.4f}")

    # figure: whole-lake net importance magnitude with error bars
    dfp = df_wl.iloc[::-1]
    plt.figure(figsize=(6, 4))
    plt.barh(dfp["feature"], dfp["abs_imp_mean"],
             xerr=dfp["abs_imp_std"], color="#4C72B0",
             edgecolor="black", linewidth=0.5, capsize=3)
    plt.xlabel(f"Mean |net whole-lake SHAP| across {n_seed} seeds (error bar = std)")
    plt.title("Whole-lake importance uncertainty (Fig. S9c, net aggregation)", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "S_wholelake_importance.png"), dpi=300)
    plt.close()

    # ---- 2. Zonal/seasonal Top-3 selection frequency ----
    df_zs = pd.DataFrame(zs_rows_all)
    if not df_zs.empty:
        # per seed: top-k features within each zone+season
        df_zs["rank"] = (df_zs.groupby(["seed", "zone", "season"])["importance"]
                         .rank(ascending=False, method="first"))
        df_zs["in_topk"] = df_zs["rank"] <= args.topk_feat
        freq = (df_zs.groupby(["zone", "season", "feature"])
                .agg(times_in_topk=("in_topk", "sum"),
                     imp_mean=("importance", "mean"),
                     imp_std=("importance", "std"))
                .reset_index())
        freq["times_in_topk"] = freq["times_in_topk"].astype(int)
        freq["freq"] = freq["times_in_topk"].astype(str) + f"/{n_seed}"
        freq = freq.sort_values(["zone", "season", "imp_mean"], ascending=[True, True, False])
        freq.to_csv(os.path.join(args.out_dir, "S_zone_season_top3_stability.csv"),
                    index=False, encoding="utf-8-sig")

    # ---- 3. Top-5 external source selection frequency ----
    df_t5 = pd.DataFrame(top5_rows_all)
    if not df_t5.empty:
        cnt = (df_t5.groupby(["zone", "station_id"])
               .agg(times_in_top5=("contribution", "size"),
                    contrib_mean=("contribution", "mean"),
                    contrib_std=("contribution", "std"))
               .reset_index())
        cnt["freq"] = cnt["times_in_top5"].astype(str) + f"/{n_seed}"
        cnt = cnt.sort_values(["zone", "times_in_top5", "contrib_mean"],
                              ascending=[True, False, False])
        cnt.to_csv(os.path.join(args.out_dir, "S_top5_source_stability.csv"),
                   index=False, encoding="utf-8-sig")

    # ---- 4. Three-source shares: mean +/- std + error-bar figure ----
    df_3s = pd.DataFrame(three_src_all)
    if not df_3s.empty:
        agg = (df_3s.groupby("zone")
               .agg(local_mean=("local_pct", "mean"), local_std=("local_pct", "std"),
                    other_mean=("other_pct", "mean"), other_std=("other_pct", "std"),
                    river_mean=("river_pct", "mean"), river_std=("river_pct", "std"))
               .reset_index())
        agg.to_csv(os.path.join(args.out_dir, "S_three_source_shares.csv"),
                   index=False, encoding="utf-8-sig")

        zones = agg["zone"].tolist()
        x = np.arange(len(zones))
        w = 0.27
        plt.figure(figsize=(9, 4))
        plt.bar(x - w, agg["local_mean"], w, yerr=agg["local_std"], capsize=2,
                label="Local lake-region", color="#AEBECD", edgecolor="black", linewidth=0.4)
        plt.bar(x, agg["other_mean"], w, yerr=agg["other_std"], capsize=2,
                label="Other lake-region", color="#C3B6D6", edgecolor="black", linewidth=0.4)
        plt.bar(x + w, agg["river_mean"], w, yerr=agg["river_std"], capsize=2,
                label="River", color="#D8C6B6", edgecolor="black", linewidth=0.4)
        plt.xticks(x, [z.replace("Lake_", "") for z in zones])
        plt.ylabel("Contribution share (%)")
        plt.title(f"Three-source share uncertainty across {n_seed} seeds")
        plt.legend(frameon=False, ncol=3, fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "S_three_source_shares.png"), dpi=300)
        plt.close()

    print("\n>>> DONE. Outputs in:", args.out_dir)
    print("    S_wholelake_importance.csv / .png")
    print("    S_zone_season_top3_stability.csv")
    print("    S_top5_source_stability.csv")
    print("    S_three_source_shares.csv / .png")


if __name__ == "__main__":
    main()
