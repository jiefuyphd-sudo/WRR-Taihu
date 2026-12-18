import warnings
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import roc_auc_score, roc_curve
import os
import random
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import numpy as np

warnings.filterwarnings('ignore')


class DataEvaluator:
    """Data Quality Evaluator"""

    def __init__(self, data_processor, generator, discriminator, device='cpu'):
        """
        Initialize the evaluator

        Args:
            data_processor: Data processor instance
            generator: Generator model
            discriminator: Discriminator model
            device: Compute device
        """
        self.data_processor = data_processor
        self.generator = generator
        self.discriminator = discriminator
        self.device = device

        self.generator.to(device)
        self.discriminator.to(device)

    def _set_seed(self, seed):
        """Set all random seeds for reproducibility"""
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def evaluate_discriminator_performance(self, test_loader, num_samples=1000, seed=42):
        """Evaluate discriminator performance (AUC metric)"""
        print("Evaluating discriminator performance...")
        self._set_seed(seed)

        self.generator.eval()
        self.discriminator.eval()

        real_scores = []
        fake_scores = []

        sample_count = 0
        with torch.no_grad():
            for real_data, target_data, adj in test_loader:
                if sample_count >= num_samples:
                    break

                batch_size = real_data.size(0)
                current_batch_size = min(batch_size, num_samples - sample_count)

                real_data = real_data[:current_batch_size].to(self.device)
                target_data = target_data[:current_batch_size].to(self.device)
                adj = adj[:current_batch_size].to(self.device)

                # Score the observed target and its synthetic counterpart given the same history.
                real_outputs = self.discriminator(target_data, real_data, adj)
                real_scores.extend(real_outputs.cpu().numpy().flatten())

                # Generate fake data
                noise_scale = 0.3
                noise = torch.randn(current_batch_size, self.generator.latent_dim).to(self.device) * noise_scale
                fake_data = self.generator(noise, real_data, adj)

                # Discriminator scores for fake data
                fake_outputs = self.discriminator(fake_data, real_data, adj)
                fake_scores.extend(fake_outputs.cpu().numpy().flatten())

                sample_count += current_batch_size

        # Calculate AUC
        y_true = np.concatenate([np.ones(len(real_scores)), np.zeros(len(fake_scores))])
        y_scores = np.concatenate([real_scores, fake_scores])
        auc_score = roc_auc_score(y_true, y_scores)

        # Calculate ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_scores)

        evaluation_results = {
            'auc_score': auc_score,
            'real_scores_min': np.min(real_scores),
            'real_scores_max': np.max(real_scores),
            'fake_scores_min': np.min(fake_scores),
            'fake_scores_max': np.max(fake_scores),
            'real_scores_std': np.std(real_scores),
            'fake_scores_std': np.std(fake_scores),
            'fpr': fpr,
            'tpr': tpr,
            'discriminator_quality': 'Good' if abs(auc_score - 0.5) < 0.1 else 'Poor'
        }

        print(f"Discriminator AUC: {auc_score:.4f}")
        print(f"Discriminator Quality: {evaluation_results['discriminator_quality']}")

        return auc_score, evaluation_results

    def compare_statistical_properties(self, real_data, synthetic_data):
        """Compare statistical properties (Handling NaN values safely)"""
        metrics = {}
        print(f"Original data shape: {real_data.shape}")
        print(f"Synthetic data shape: {synthetic_data.shape}")

        print("Original Data Statistics:")
        print(f"Mean: {np.nanmean(real_data):.3f} ± {np.nanstd(real_data):.3f}")
        print(f"Range: {np.nanmin(real_data):.3f} ~ {np.nanmax(real_data):.3f}")

        print("Synthetic Data Statistics:")
        print(f"Mean: {np.nanmean(synthetic_data):.3f} ± {np.nanstd(synthetic_data):.3f}")
        print(f"Range: {np.nanmin(synthetic_data):.3f} ~ {np.nanmax(synthetic_data):.3f}")

        metrics['mean_correlation'] = np.corrcoef(
            np.nanmean(real_data, axis=(0, 2)).flatten(),
            np.nanmean(synthetic_data, axis=(0, 2)).flatten()
        )[0, 1]

        metrics['std_correlation'] = np.corrcoef(
            np.nanstd(real_data, axis=(0, 2)).flatten(),
            np.nanstd(synthetic_data, axis=(0, 2)).flatten()
        )[0, 1]

        return metrics

    def evaluate_statistical_distribution(self, original_data, synthetic_data, feature_names):
        """Evaluate statistical distribution similarities"""
        print("Evaluating statistical distributions...")

        num_stations, num_features, original_time_steps = original_data.shape
        _, _, synthetic_time_steps = synthetic_data.shape

        distribution_results = {
            'feature_comparisons': {},
            'overall_metrics': {}
        }

        csv_data = []

        for feature_idx in range(num_features):
            feature_name = feature_names[feature_idx]

            original_feature_i = original_data[:, feature_idx, :]
            synthetic_feature_i = synthetic_data[:, feature_idx, :]

            original_valid_data = []
            synthetic_valid_data = []

            for station_idx in range(num_stations):
                orig_station_data = original_feature_i[station_idx, :]
                orig_valid = orig_station_data[~np.isnan(orig_station_data)]
                if len(orig_valid) > 0:
                    original_valid_data.extend(orig_valid)

                syn_station_data = synthetic_feature_i[station_idx, :]
                syn_valid = syn_station_data[~np.isnan(syn_station_data)]
                if len(syn_valid) > 0:
                    synthetic_valid_data.extend(syn_valid)

            original_feature_clean = np.array(original_valid_data)
            synthetic_feature_clean = np.array(synthetic_valid_data)

            if len(original_feature_clean) == 0:
                print(f"[Warning] Original data for feature '{feature_name}' is entirely NaN")
                continue

            if len(synthetic_feature_clean) == 0:
                print(f"[Warning] Synthetic data for feature '{feature_name}' is entirely NaN")
                continue

            orig_mean = np.mean(original_feature_clean)
            orig_std = np.std(original_feature_clean)

            syn_mean = np.mean(synthetic_feature_clean)
            syn_std = np.std(synthetic_feature_clean)

            mean_similarity = 1 - abs(orig_mean - syn_mean) / (abs(orig_mean) + 1e-8)
            std_similarity = 1 - abs(orig_std - syn_std) / (abs(orig_std) + 1e-8)

            orig_cov = self._compute_covariance_matrix_with_nan(original_feature_i)
            syn_cov = self._compute_covariance_matrix_with_nan(synthetic_feature_i)

            cov_res = self._compute_matrix_similarity(orig_cov, syn_cov)

            if isinstance(cov_res, tuple):
                cov_similarity = cov_res[0]
            else:
                cov_similarity = cov_res

            csv_data.append({
                'feature': feature_name,
                'orig_mean': orig_mean,
                'syn_mean': syn_mean,
                'mean_similarity': mean_similarity,
                'orig_std': orig_std,
                'syn_std': syn_std,
                'std_similarity': std_similarity,
                'cov_similarity': cov_similarity,
                'orig_samples': len(original_feature_clean),
                'syn_samples': len(synthetic_feature_clean)
            })

            distribution_results['feature_comparisons'][feature_name] = {
                'original': {
                    'mean': orig_mean,
                    'std': orig_std,
                    'valid_samples': len(original_feature_clean)
                },
                'synthetic': {
                    'mean': syn_mean,
                    'std': syn_std,
                    'valid_samples': len(synthetic_feature_clean)
                },
                'similarities': {
                    'mean_similarity': mean_similarity,
                    'std_similarity': std_similarity,
                    'covariance_similarity': cov_similarity
                }
            }

        if csv_data:
            df = pd.DataFrame(csv_data)
            columns_order = [
                'feature', 'orig_mean', 'syn_mean', 'mean_similarity',
                'orig_std', 'syn_std', 'std_similarity',
                'cov_similarity', 'orig_samples', 'syn_samples'
            ]
            df = df[columns_order]
            try:
                df.to_csv('orig_syn_statistical.csv', index=False, float_format='%.6f', encoding='gbk')
                print(f"Statistical results saved to: orig_syn_statistical.csv")
            except Exception:
                print("[Warning] Failed to save CSV, likely a permission or file lock issue")
        else:
            print("[Warning] No valid data to save to CSV")

        similarity_metrics = {
            'mean': [], 'std': [], 'covariance': []
        }

        for feature_name in feature_names:
            if feature_name in distribution_results['feature_comparisons']:
                similarities = distribution_results['feature_comparisons'][feature_name]['similarities']
                similarity_metrics['mean'].append(similarities['mean_similarity'])
                similarity_metrics['std'].append(similarities['std_similarity'])
                similarity_metrics['covariance'].append(similarities['covariance_similarity'])

        for metric in similarity_metrics:
            if len(similarity_metrics[metric]) == 0:
                similarity_metrics[metric] = [0]
                print(f"[Warning] Failed to calculate {metric} similarity for all features")

        distribution_results['overall_metrics'] = {
            'mean_similarity': np.mean(similarity_metrics['mean']),
            'std_similarity': np.mean(similarity_metrics['std']),
            'covariance_similarity': np.mean(similarity_metrics['covariance'])
        }

        return distribution_results

    def _compute_covariance_matrix_with_nan(self, data):
        """Compute covariance matrix handling NaN values"""
        num_stations = data.shape[0]
        cov_matrix = np.zeros((num_stations, num_stations))

        for i in range(num_stations):
            for j in range(num_stations):
                data_i = data[i, :]
                data_j = data[j, :]

                valid_mask = ~np.isnan(data_i) & ~np.isnan(data_j)
                valid_data_i = data_i[valid_mask]
                valid_data_j = data_j[valid_mask]

                if len(valid_data_i) > 1:
                    cov_value = np.cov(valid_data_i, valid_data_j)[0, 1]
                    cov_matrix[i, j] = cov_value
                else:
                    cov_matrix[i, j] = 0

        return cov_matrix

    def evaluate_temporal_consistency(self, original_data, synthetic_data, feature_names, plot_acf_pacf=True):
        """Evaluate temporal consistency using Spearman correlation"""
        print("Evaluating temporal consistency (Spearman + avg p-value)...")

        num_stations, num_features, total_len = original_data.shape
        synthetic_len = synthetic_data.shape[2]

        if synthetic_len % total_len != 0:
            raise ValueError(
                f"Synthetic length ({synthetic_len}) is not an integer multiple of total_len ({total_len})")

        num_samples = synthetic_len // total_len

        temporal_results = {'feature_scores': {}, 'overall_score': {}}
        all_feature_spearman = []
        all_feature_spearman_p = []

        for f_idx in range(num_features):
            f_name = feature_names[f_idx]
            spearman_rs, spearman_ps = [], []

            for s_idx in range(num_stations):
                orig_series = original_data[s_idx, f_idx, :]
                if np.all(np.isnan(orig_series)):
                    continue

                sample_list = []
                for sample_idx in range(num_samples):
                    series = synthetic_data[s_idx, f_idx, sample_idx: sample_idx + num_samples * total_len: num_samples]
                    if series.shape[0] != total_len or np.all(np.isnan(series)):
                        continue
                    sample_list.append(series)

                if len(sample_list) == 0:
                    continue

                mean_series = np.nanmean(np.stack(sample_list, axis=0), axis=0)

                mask = ~np.isnan(orig_series) & ~np.isnan(mean_series)
                if mask.sum() < 3:
                    continue

                orig_clean = np.asarray(orig_series[mask], dtype=float)
                synth_clean = np.asarray(mean_series[mask], dtype=float)

                try:
                    s_r, s_p = spearmanr(orig_clean, synth_clean)
                except Exception:
                    continue

                if np.isfinite(s_r):
                    spearman_rs.append(s_r)
                    spearman_ps.append(s_p)

            if len(spearman_rs) > 0:
                avg_s_r = np.mean(spearman_rs)
                avg_s_p = np.mean(spearman_ps)

                temporal_results['feature_scores'][f_name] = {
                    'spearman_avg_r': float(avg_s_r),
                    'spearman_avg_p': float(avg_s_p),
                    'valid_stations_spearman': len(spearman_rs)
                }

                all_feature_spearman.append(avg_s_r)
                all_feature_spearman_p.append(avg_s_p)

                print(f"Feature {f_name}: Spearman={avg_s_r:.3f} (p={avg_s_p:.3f}), Valid Stations={len(spearman_rs)}")
            else:
                temporal_results['feature_scores'][f_name] = {}

        temporal_results['overall_score'] = {
            'spearman_ave_r': float(np.mean(all_feature_spearman)) if all_feature_spearman else np.nan,
            'spearman_ave_p': float(np.mean(all_feature_spearman_p)) if all_feature_spearman_p else np.nan
        }

        print(
            "\nOverall (Feature Average): ",
            f"Spearman r={temporal_results['overall_score']['spearman_ave_r']:.3f} "
            f"(p={temporal_results['overall_score']['spearman_ave_p']:.3f})"
        )

        return temporal_results

    def _compute_acf_numpy(self, x, nlags):
        """Numpy-based ACF computation handling NaNs"""
        x = np.array(x)
        n = len(x)
        if n == 0:
            return np.full(nlags + 1, np.nan)

        x_mean = np.nanmean(x)
        x_centered = x - x_mean

        var = np.nanvar(x)
        if var == 0:
            return np.full(nlags + 1, 0)

        acf = np.zeros(nlags + 1)
        acf[0] = 1.0

        for k in range(1, nlags + 1):
            head = x_centered[:-k]
            tail = x_centered[k:]

            mask = ~np.isnan(head) & ~np.isnan(tail)
            if np.sum(mask) > 1:
                cov = np.mean(head[mask] * tail[mask])
                acf[k] = cov / var
            else:
                acf[k] = 0.0
        return acf

    def evaluate_acf_score(self, original_data, synthetic_data, feature_names):
        """Compute multi-lag ACF Score normalized by RMSE"""
        calc_lag = 24
        print(f"Evaluating multi-lag ACF Score (RMSE, Lag=3/12/24)...")

        num_stations, num_features, total_len = original_data.shape
        synthetic_len = synthetic_data.shape[2]
        num_samples = synthetic_len // total_len

        acf_results = {
            'feature_scores': {},
            'overall_short_3': 0.0,
            'overall_seasonal_12': 0.0,
            'overall_long_24': 0.0
        }

        all_short_scores = []
        all_seasonal_scores = []
        all_long_scores = []

        for f_idx in range(num_features):
            feature_name = feature_names[f_idx]
            feat_short = []
            feat_seasonal = []
            feat_long = []

            for s_idx in range(num_stations):
                orig_series = original_data[s_idx, f_idx, :]
                if np.all(np.isnan(orig_series)):
                    continue
                real_acf = self._compute_acf_numpy(orig_series, calc_lag)

                sample_acfs = []
                for sample_idx in range(num_samples):
                    series = synthetic_data[s_idx, f_idx, sample_idx: sample_idx + num_samples * total_len: num_samples]
                    if series.shape[0] != total_len or np.all(np.isnan(series)):
                        continue
                    sample_acfs.append(self._compute_acf_numpy(series, calc_lag))

                if not sample_acfs:
                    continue
                mean_syn_acf = np.nanmean(np.array(sample_acfs), axis=0)

                # (1) Short-term (Lag 1-3)
                diff_s = real_acf[1:4] - mean_syn_acf[1:4]
                valid_s = ~np.isnan(diff_s)
                if np.sum(valid_s) > 0:
                    rmse_s = np.sqrt(np.mean(diff_s[valid_s] ** 2))
                    feat_short.append(rmse_s)

                # (2) Seasonal (Lag 1-12)
                diff_m = real_acf[1:13] - mean_syn_acf[1:13]
                valid_m = ~np.isnan(diff_m)
                if np.sum(valid_m) > 0:
                    rmse_m = np.sqrt(np.mean(diff_m[valid_m] ** 2))
                    feat_seasonal.append(rmse_m)

                # (3) Long-term (Lag 1-24)
                diff_l = real_acf[1:] - mean_syn_acf[1:]
                valid_l = ~np.isnan(diff_l)
                if np.sum(valid_l) > 0:
                    rmse_l = np.sqrt(np.mean(diff_l[valid_l] ** 2))
                    feat_long.append(rmse_l)

            if feat_short and feat_seasonal and feat_long:
                avg_s = np.mean(feat_short)
                avg_m = np.mean(feat_seasonal)
                avg_l = np.mean(feat_long)

                acf_results['feature_scores'][feature_name] = {
                    'short': avg_s,
                    'seasonal': avg_m,
                    'long': avg_l
                }

                all_short_scores.append(avg_s)
                all_seasonal_scores.append(avg_m)
                all_long_scores.append(avg_l)
            else:
                acf_results['feature_scores'][feature_name] = {'short': np.nan, 'seasonal': np.nan, 'long': np.nan}

        if all_short_scores:
            acf_results['overall_short_3'] = np.mean(all_short_scores)
            acf_results['overall_seasonal_12'] = np.mean(all_seasonal_scores)
            acf_results['overall_long_24'] = np.mean(all_long_scores)

        return acf_results

    def evaluate_inter_feature_correlations(self, original_data, synthetic_data, feature_names, save_plot_path=None):
        """Evaluate physical consistency among features (Feature-Feature Correlation Matrix)"""
        print("Evaluating inter-feature physical consistency (Feature-Feature Correlation Matrix)...")

        exclude_keywords = ['Inflow', 'Outflow']

        keep_indices = []
        eval_feature_names = []
        excluded_features = []

        for i, name in enumerate(feature_names):
            if any(keyword in name for keyword in exclude_keywords):
                excluded_features.append(name)
            else:
                keep_indices.append(i)
                eval_feature_names.append(name)

        if len(keep_indices) < len(feature_names):
            print(
                f"  -> [Info] Excluded the following features from dependency matrix calculation: {excluded_features}")
            data_orig_use = original_data[:, keep_indices, :]
            data_syn_use = synthetic_data[:, keep_indices, :]
        else:
            data_orig_use = original_data
            data_syn_use = synthetic_data
            eval_feature_names = feature_names

        num_stations, num_features, total_len = data_orig_use.shape

        synthetic_len = data_syn_use.shape[2]
        num_samples = synthetic_len // total_len

        # Realizations are consecutive within each target month.
        syn_reshaped = data_syn_use.reshape(num_stations, num_features, total_len, num_samples)
        synthetic_mean = np.nanmean(syn_reshaped, axis=3)

        def compute_avg_correlation_matrix(data_3d):
            sum_corr_matrix = np.zeros((num_features, num_features))
            valid_station_counts = np.zeros((num_features, num_features))

            for s in range(num_stations):
                site_data = data_3d[s, :, :]
                if np.all(np.isnan(site_data)):
                    continue

                for i in range(num_features):
                    for j in range(num_features):
                        if i == j:
                            continue
                        ts_i = site_data[i, :]
                        ts_j = site_data[j, :]
                        mask = ~np.isnan(ts_i) & ~np.isnan(ts_j)

                        if mask.sum() > 2:
                            try:
                                r, _ = pearsonr(ts_i[mask], ts_j[mask])
                                if np.isfinite(r):
                                    sum_corr_matrix[i, j] += r
                                    valid_station_counts[i, j] += 1
                            except Exception:
                                pass

            avg_matrix = np.zeros((num_features, num_features))
            for i in range(num_features):
                for j in range(num_features):
                    if i == j:
                        avg_matrix[i, j] = 1.0
                    elif valid_station_counts[i, j] > 0:
                        avg_matrix[i, j] = sum_corr_matrix[i, j] / valid_station_counts[i, j]
            return avg_matrix

        matrix_orig = compute_avg_correlation_matrix(data_orig_use)
        matrix_syn = compute_avg_correlation_matrix(synthetic_mean)

        mask_off_diag = ~np.eye(num_features, dtype=bool)

        product_matrix = matrix_orig * matrix_syn
        same_direction_count = np.sum((product_matrix > 0) & mask_off_diag)
        total_off_diag = num_features * num_features - num_features

        if total_off_diag > 0:
            direction_score = same_direction_count / total_off_diag
        else:
            direction_score = 1.0

        critical_threshold = 0.3
        critical_flips_mask = (np.abs(matrix_orig) > critical_threshold) & (product_matrix < 0) & mask_off_diag
        num_critical_flips = np.sum(critical_flips_mask) / 2

        diff_matrix = matrix_orig - matrix_syn
        frobenius_norm = np.linalg.norm(diff_matrix)

        if total_off_diag <= 0:
            max_possible_diff = 1.0
        else:
            max_possible_diff = np.sqrt(total_off_diag * 4)

        similarity_score = max(0, 1 - (frobenius_norm / (max_possible_diff + 1e-8)))

        print(f"  - Correlation Matrix Difference (Frobenius Norm): {frobenius_norm:.4f}")
        print(f"  - Structural Similarity Score: {similarity_score:.4f}")
        print(f"  - Direction Consistency: {direction_score:.2%}")
        if num_critical_flips > 0:
            print(
                f"  [Warning] Detected {int(num_critical_flips)} pairs of highly correlated features with sign inversion!")
        else:
            print(f"  - Highly Correlated Sign Inversions: 0 (Perfect)")

        if save_plot_path:
            plt.figure(figsize=(24, 7))

            plt.subplot(1, 3, 1)
            sns.heatmap(matrix_orig, cmap='coolwarm', vmin=-1, vmax=1, annot=True, fmt=".2f",
                        xticklabels=eval_feature_names, yticklabels=eval_feature_names)
            plt.title("Original Data Correlation (No Flow)")

            plt.subplot(1, 3, 2)
            sns.heatmap(matrix_syn, cmap='coolwarm', vmin=-1, vmax=1, annot=True, fmt=".2f",
                        xticklabels=eval_feature_names, yticklabels=[])
            plt.title(f"Synthetic Data Correlation\nDirection Match: {direction_score:.1%}")

            plt.subplot(1, 3, 3)
            sns.heatmap(diff_matrix, cmap='bwr', center=0, annot=True, fmt=".2f",
                        xticklabels=eval_feature_names, yticklabels=[])
            plt.title(
                f"Difference (Orig - Syn)\nNorm: {frobenius_norm:.2f} | Critical Flips: {int(num_critical_flips)}")

            plt.tight_layout()
            plt.savefig(save_plot_path, bbox_inches='tight', dpi=100)
            plt.close()
            print(f"  - Heatmap saved to: {save_plot_path}")

        return {
            'frobenius_norm': frobenius_norm,
            'similarity_score': similarity_score,
            'direction_score': direction_score,
            'critical_flips': int(num_critical_flips),
            'matrix_orig': matrix_orig,
            'matrix_syn': matrix_syn,
            'feature_names': eval_feature_names
        }

    def evaluate_spatial_correlation(self, original_data, synthetic_data, feature_names, adjacency_matrix):
        """Evaluate spatial correlation"""
        print("Evaluating spatial correlation...")

        num_stations, num_features, time_steps = original_data.shape
        num_samples = synthetic_data.shape[0]

        spatial_results = {
            'feature_spatial_correlations': {},
            'overall_spatial_correlation': 0
        }

        all_spatial_similarity = []
        all_spatial_sim_p = []
        all_adjacency_similarity = []

        for feature_idx in range(num_features):
            feature_name = feature_names[feature_idx]

            original_spatial_corr = self._compute_spatial_correlation_matrix_with_nan(original_data[:, feature_idx, :])

            synthetic_spatial_corr = self._compute_spatial_correlation_matrix_with_nan(
                synthetic_data[:, feature_idx, :].reshape(num_stations, -1)
            )

            if np.all(np.isnan(original_spatial_corr)) or np.all(np.isnan(synthetic_spatial_corr)):
                continue

            spatial_similarity, spatial_sim_p = self._compute_matrix_similarity(
                original_spatial_corr, synthetic_spatial_corr
            )

            orig_adj_correlation = self._compute_adjacency_correlation(original_spatial_corr, adjacency_matrix)
            syn_adj_correlation = self._compute_adjacency_correlation(synthetic_spatial_corr, adjacency_matrix)
            adj_sim_score = 1 - abs(orig_adj_correlation - syn_adj_correlation)

            spatial_results['feature_spatial_correlations'][feature_name] = {
                'spatial_similarity': spatial_similarity,
                'spatial_similarity_p': spatial_sim_p,
                'adjacency_correlation_similarity': adj_sim_score
            }

            all_spatial_similarity.append(spatial_similarity)
            all_spatial_sim_p.append(spatial_sim_p)
            all_adjacency_similarity.append(adj_sim_score)

        if all_spatial_similarity:
            spatial_results.update({
                'overall_spatial_similarity': np.mean(all_spatial_similarity),
                'overall_spatial_similarity_p': np.mean(all_spatial_sim_p),
                'overall_adjacency_similarity': np.mean(all_adjacency_similarity)
            })
        else:
            spatial_results.update({
                'overall_spatial_similarity': 0,
                'overall_spatial_similarity_p': 1.0,
                'overall_adjacency_similarity': 0
            })
            print("[Warning] Failed to compute spatial correlation for all features")

        return spatial_results

    def _compute_spatial_correlation_matrix_with_nan(self, data):
        """Compute spatial correlation matrix handling NaNs"""
        num_stations = data.shape[0]
        correlation_matrix = np.zeros((num_stations, num_stations))

        for i in range(num_stations):
            for j in range(i, num_stations):
                if i == j:
                    correlation_matrix[i, j] = 1.0
                else:
                    data_i = data[i, :]
                    data_j = data[j, :]

                    valid_mask = ~np.isnan(data_i) & ~np.isnan(data_j)
                    valid_data_i = data_i[valid_mask]
                    valid_data_j = data_j[valid_mask]

                    if len(valid_data_i) >= 2:
                        try:
                            correlation = np.corrcoef(valid_data_i, valid_data_j)[0, 1]
                            if np.isnan(correlation):
                                correlation = 0.0
                        except Exception:
                            correlation = 0.0
                    else:
                        correlation = 0.0

                    correlation_matrix[i, j] = correlation
                    correlation_matrix[j, i] = correlation

        return correlation_matrix

    def _compute_matrix_similarity(self, matrix1, matrix2):
        """Compute matrix similarity handling NaNs. Returns: (similarity, p_value)"""
        from scipy.stats import pearsonr

        flat1 = matrix1.flatten()
        flat2 = matrix2.flatten()

        valid_mask = ~np.isnan(flat1) & ~np.isnan(flat2)

        if np.sum(valid_mask) < 2:
            return 0.0, 1.0

        valid_flat1 = flat1[valid_mask]
        valid_flat2 = flat2[valid_mask]

        try:
            similarity, p_value = pearsonr(valid_flat1, valid_flat2)

            if np.isnan(similarity):
                similarity = 0.0
            if np.isnan(p_value):
                p_value = 1.0

            return similarity, p_value

        except Exception:
            return 0.0, 1.0

    def _compute_adjacency_correlation(self, correlation_matrix, adjacency_matrix):
        """Compute correlation with adjacency matrix handling NaNs"""
        from scipy.stats import pearsonr

        corr_flat = correlation_matrix.flatten()
        adj_flat = adjacency_matrix.flatten()

        valid_mask = ~np.isnan(corr_flat) & ~np.isnan(adj_flat)
        valid_corr = corr_flat[valid_mask]
        valid_adj = adj_flat[valid_mask]

        if len(valid_corr) < 2:
            return 0.0

        try:
            correlation, _ = pearsonr(valid_corr, valid_adj)
            return correlation if not np.isnan(correlation) else 0.0
        except Exception:
            return 0.0

    def _compute_spatial_correlation_matrix(self, data):
        """Original spatial correlation calculation (wraps the NaN-handling version)"""
        return self._compute_spatial_correlation_matrix_with_nan(data)

    def _generate_roc_plot(self, discriminator_results):
        """Generate and save ROC curve plot"""
        os.makedirs('evaluation_plots', exist_ok=True)

        plt.figure(figsize=(10, 8))

        plt.plot(discriminator_results['fpr'], discriminator_results['tpr'],
                 linewidth=2, label=f'ROC Curve (AUC = {discriminator_results["auc_score"]:.4f})')

        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier (AUC = 0.5)')

        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve for Discriminator Performance')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.savefig('evaluation_plots/roc_curve.png', dpi=300, bbox_inches='tight')
        plt.close()

        print("ROC curve plot saved to: evaluation_plots/roc_curve.png")

    def generate_comprehensive_report(self, original_data, synthetic_data, feature_names, adjacency_matrix, test_loader,
                                      report_file, seed=32):
        """Generate comprehensive evaluation report"""
        print("Generating evaluation report...")

        auc_score, discriminator_results = self.evaluate_discriminator_performance(test_loader, seed=seed)

        original_eval = original_data.copy()
        synthetic_eval = synthetic_data.copy()
        feature_names_eval = list(feature_names).copy()

        metric = self.compare_statistical_properties(original_eval, synthetic_eval)
        distribution_results = self.evaluate_statistical_distribution(original_eval, synthetic_eval, feature_names_eval)

        temporal_results = self.evaluate_temporal_consistency(original_eval, synthetic_eval, feature_names_eval)
        acf_results = self.evaluate_acf_score(original_eval, synthetic_eval, feature_names_eval)

        spatial_results = self.evaluate_spatial_correlation(original_eval, synthetic_eval, feature_names_eval,
                                                            adjacency_matrix)

        report_dir = os.path.dirname(report_file)
        if not os.path.exists(report_dir) and report_dir != '':
            os.makedirs(report_dir)

        heatmap_filename = "correlation_heatmap.png"
        heatmap_path = os.path.join(report_dir, heatmap_filename)

        dependency_results = self.evaluate_inter_feature_correlations(
            original_eval,
            synthetic_eval,
            feature_names_eval,
            save_plot_path=heatmap_path
        )

        self._generate_html_report(
            discriminator_results,
            metric,
            distribution_results,
            temporal_results,
            acf_results,
            spatial_results,
            dependency_results,
            report_file,
            heatmap_filename
        )

        self._generate_roc_plot(discriminator_results)

        result = {
            'overall_score': auc_score,
            'real_scores_min': discriminator_results['real_scores_min'],
            'real_scores_max': discriminator_results['real_scores_max'],
            'fake_scores_min': discriminator_results['fake_scores_min'],
            'fake_scores_max': discriminator_results['fake_scores_max'],

            'statistical_correlation': distribution_results['overall_metrics'],
            'temporal_consistency': temporal_results['overall_score'],
            'acf_score_3': acf_results['overall_short_3'],
            'acf_score_12': acf_results['overall_seasonal_12'],
            'spatial_correlation(syn_with_ori)': spatial_results['overall_spatial_similarity'],
            'spatial_correlation(syn.adj_with_ori.adj)': spatial_results['overall_adjacency_similarity'],

            'physical_consistency_diff_norm': dependency_results['frobenius_norm'],
            'physical_consistency_score': dependency_results['similarity_score'],
            'physical_consistency_direction': dependency_results.get('direction_score', 0),
            'physical_consistency_critical_flips': dependency_results.get('critical_flips', 0),

            'discriminator_results': discriminator_results,
        }

        return result

    def _generate_html_report(self, discriminator_results, metric, distribution_results, temporal_results, acf_results,
                              spatial_results, dependency_results, save_path, heatmap_filename=None):
        """Generate complete HTML report (English Version)"""

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Data Quality Evaluation Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; }}
                .metric {{ margin: 10px 0; }}
                .good {{ color: green; }}
                .poor {{ color: red; }}
                .warning {{ color: orange; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <h1>Data Quality Evaluation Report</h1>

            <div class="section">
                <h2>1. Discriminator Performance Evaluation</h2>
                <div class="metric">
                    <strong>AUC Score:</strong> {discriminator_results['auc_score']:.4f}
                    <span class="{'good' if discriminator_results['discriminator_quality'] == 'Good' else 'poor'}">
                        ({discriminator_results['discriminator_quality']})
                    </span>
                </div>
                <div class="metric">
                    <strong>Real Data Discriminator Scores:</strong> {discriminator_results['real_scores_min']:.4f} ~ {discriminator_results['real_scores_max']:.4f}
                </div>
                <div class="metric">
                    <strong>Synthetic Data Discriminator Scores:</strong> {discriminator_results['fake_scores_min']:.4f} ~ {discriminator_results['fake_scores_max']:.4f}
                </div>
            </div>

            <div class="section">
                <h2>2. Statistical Distribution Evaluation</h2>
                <div class="metric">
                    <strong>Mean Distribution Similarity:</strong> {distribution_results['overall_metrics']['mean_similarity']:.4f}
                    <strong>Std Distribution Similarity:</strong> {distribution_results['overall_metrics']['std_similarity']:.4f}
                    <strong>Covariance Distribution Similarity:</strong> {distribution_results['overall_metrics']['covariance_similarity']:.4f}
                </div>
                <table>
                    <tr>
                        <th>Feature</th>
                        <th>Mean Similarity</th>
                        <th>Std Similarity</th>
                        <th>Covariance Similarity</th>
                    </tr>
        """
        for feature_name, results in distribution_results['feature_comparisons'].items():
            similarities = results['similarities']
            html_content += f"""
                    <tr>
                        <td>{feature_name}</td>
                        <td>{similarities['mean_similarity']:.4f}</td>
                        <td>{similarities['std_similarity']:.4f}</td>
                        <td>{similarities['covariance_similarity']:.4f}</td>
                    </tr>
            """

        overall_temp = temporal_results.get('overall_score', {})
        overall_short = acf_results.get('overall_short_3', 0.0)
        overall_seasonal = acf_results.get('overall_seasonal_12', 0.0)
        overall_long = acf_results.get('overall_long_24', 0.0)

        html_content += f"""
                </table>
            </div>

            <div class="section">
                <h2>3. Temporal Consistency</h2>

                <div class="metric">
                    <strong>Overall Spearman:</strong> {overall_temp.get('spearman_ave_r', 0):.4f}

                    <div style="margin-top: 15px; display: flex; gap: 20px;">
                        <div style="flex: 1; padding: 10px; background-color: #e3f2fd; border-left: 4px solid #2196f3;">
                            <strong>Short-term (Lag=3):</strong> 
                            <span style="font-size: 1.3em; color: #0d47a1; font-weight: bold;">{overall_short:.4f}</span>
                        </div>
                        <div style="flex: 1; padding: 10px; background-color: #f1f8e9; border-left: 4px solid #4caf50;">
                            <strong>Seasonal (Lag=12):</strong> 
                            <span style="font-size: 1.3em; color: #2e7d32; font-weight: bold;">{overall_seasonal:.4f}</span>
                        </div>
                        <div style="flex: 1; padding: 10px; background-color: #fff3e0; border-left: 4px solid #ff9800;">
                            <strong>Long-term (Lag=24):</strong> 
                            <span style="font-size: 1.3em; color: #ef6c00; font-weight: bold;">{overall_long:.4f}</span>
                        </div>
                    </div>
                </div>

                <table>
                    <tr>
                        <th rowspan="2" style="vertical-align: middle;">Feature</th>
                        <th colspan="2" style="text-align: center;">Trend Correlation</th>
                        <th colspan="3" style="text-align: center; background-color: #f5f5f5;">ACF Score (Lower is Better)</th>
                    </tr>
                    <tr>
                        <th>Spearman</th>
                        <th>p_value</th>
                        <th style="background-color: #e3f2fd;">Lag=3</th>
                        <th style="background-color: #e8f5e9;">Lag=12</th>
                        <th style="background-color: #fff3e0;">Lag=24</th>
                    </tr>
        """

        for feature_name in temporal_results['feature_scores'].keys():
            temp_res = temporal_results['feature_scores'][feature_name]

            s_r = temp_res.get('spearman_avg_r', float('nan'))
            s_p = temp_res.get('spearman_avg_p', 1.0)

            p_color = "green" if s_p < 0.05 else "#999"
            p_weight = "bold" if s_p < 0.05 else "normal"
            p_text = f"{s_p:.4f}"

            feat_acf = acf_results['feature_scores'].get(feature_name, {})
            score_s = feat_acf.get('short', float('nan'))
            score_m = feat_acf.get('seasonal', float('nan'))
            score_l = feat_acf.get('long', float('nan'))

            html_content += f"""
                    <tr>
                        <td>{feature_name}</td>
                        <td>{s_r:.4f}</td> 
                        <td style="color: {p_color}; font-weight: {p_weight};">{p_text}</td>
                        <td style="background-color: #e3f2fd; font-weight: bold;">{score_s:.4f}</td> 
                        <td style="background-color: #e8f5e9; font-weight: bold;">{score_m:.4f}</td> 
                        <td style="background-color: #fff3e0; font-weight: bold;">{score_l:.4f}</td>
                    </tr>
                """

        html_content += """
                        </table>
                    </div>
        """

        html_content += f"""
            <div class="section">
                <h2>4. Spatial Correlation Evaluation</h2>
                <div class="metric">
                    <strong>Mean Spatial Correlation Similarity:</strong> {spatial_results['overall_spatial_similarity']:.4f}
                    <span style="color: #666; font-size: 0.9em;">(Avg P-value: {spatial_results['overall_spatial_similarity_p']:.4f})</span>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    <strong>Adjacency Matrix Correlation Similarity:</strong> {spatial_results['overall_adjacency_similarity']:.4f}
                </div>
                <table>
                    <tr>
                        <th>Feature</th>
                        <th>Spatial Matrix Similarity (Pearson)</th>
                        <th>Significance (P-value)</th>
                        <th>Adjacency Correlation Similarity</th>
                    </tr>
            """

        for feature_name, results in spatial_results['feature_spatial_correlations'].items():
            p_val = results.get('spatial_similarity_p', 1.0)
            p_style = "color: green; font-weight: bold;" if p_val < 0.05 else "color: red;"

            html_content += f"""
                        <tr>
                            <td>{feature_name}</td>
                            <td>{results['spatial_similarity']:.4f}</td>
                            <td style="{p_style}">{p_val:.4e}</td>
                            <td>{results['adjacency_correlation_similarity']:.4f}</td>
                        </tr>
                """

        html_content += """
                </table>
            </div>
            """

        frob_norm = dependency_results['frobenius_norm']
        sim_score = dependency_results['similarity_score']
        direction_score = dependency_results.get('direction_score', 0)
        critical_flips = dependency_results.get('critical_flips', 0)
        score_color = 'good' if sim_score > 0.8 else ('warning' if sim_score > 0.5 else 'poor')
        flip_color = 'good' if critical_flips == 0 else 'poor'

        html_content += f"""
                    <div class="section">
                        <h2>5. Inter-Feature Dependency Evaluation (Physical Consistency)</h2>
                        <div class="metric">
                            <strong>Matrix Structural Similarity (Score):</strong> 
                            <span class="{score_color}" style="font-size: 1.2em;">{sim_score:.4f}</span> 
                        </div>
                        <div class="metric">
                            <strong>Matrix Difference Norm:</strong> {frob_norm:.4f}
                        </div>
                        <div class="metric">
                            <strong>Direction Consistency:</strong> {direction_score:.2%}
                        </div>
                        <div class="metric">
                            <strong>Sign Inversions:</strong> 
                            <span class="{flip_color}">{critical_flips}</span> pairs
                        </div>
                """

        if heatmap_filename:
            html_content += f"""
                        <div style="margin-top: 20px; text-align: center;">
                            <img src="{heatmap_filename}" alt="Correlation Heatmap" style="max-width: 100%; border: 1px solid #ddd; box-shadow: 0 0 10px rgba(0,0,0,0.1);">
                        </div>
            """

        html_content += """
                    </div>
                </body>
                </html>
                """

        try:
            if 'feature_names' in dependency_results:
                feat_list = dependency_results['feature_names']
            else:
                feat_list = list(distribution_results['feature_comparisons'].keys())

            mat_orig = dependency_results['matrix_orig']
            mat_syn = dependency_results['matrix_syn']
            mat_diff = mat_orig - mat_syn

            if len(feat_list) != mat_orig.shape[0]:
                feat_list = feat_list[:mat_orig.shape[0]]

            csv_save_path = save_path.replace('.html', '_matrices.csv')
            with open(csv_save_path, 'w', encoding='gbk', newline='') as f:
                f.write("Original Data Feature Correlation Matrix\n")
                pd.DataFrame(mat_orig, index=feat_list, columns=feat_list).to_csv(f, float_format='%.4f')
                f.write("\nSynthetic Data Feature Correlation Matrix\n")
                pd.DataFrame(mat_syn, index=feat_list, columns=feat_list).to_csv(f, float_format='%.4f')
                f.write("\nDifference Matrix\n")
                pd.DataFrame(mat_diff, index=feat_list, columns=feat_list).to_csv(f, float_format='%.4f')
            print(f"Feature correlation matrices saved to: {csv_save_path}")
        except Exception as e:
            print(f"[Warning] Failed to save matrix CSV: {e}")

        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        print(f"HTML report saved to: {save_path}")