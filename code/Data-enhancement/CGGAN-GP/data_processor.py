import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader
import warnings
import joblib

warnings.filterwarnings("ignore")


# ==========================================
# Dataset Classes
# ==========================================
class WaterQualityDataset(Dataset):


    def __init__(self, data, adjacency_matrix, sequence_length=12, prediction_horizon=1, random_sampling=True):
        if prediction_horizon < 1:
            print("[Warning] prediction_horizon < 1, automatically corrected to 1")
            prediction_horizon = 1

        self.data = torch.FloatTensor(data)
        self.adjacency_matrix = torch.FloatTensor(adjacency_matrix)
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.random_sampling = random_sampling

        self.num_samples = self.data.shape[2] - sequence_length - prediction_horizon + 1
        if self.num_samples <= 0:
            max_possible_sequence = self.data.shape[2] - prediction_horizon
            if max_possible_sequence > 0:
                self.sequence_length = max_possible_sequence
                self.num_samples = 1
            else:
                raise ValueError(f"Insufficient number of time steps in data ({self.data.shape[2]})")

        if not random_sampling:
            self.sequential_indices = list(range(self.num_samples))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        sample_idx = idx if self.random_sampling else self.sequential_indices[idx]

        x = self.data[:, :, sample_idx:sample_idx + self.sequence_length]
        y = self.data[:, :, sample_idx + self.sequence_length:sample_idx + self.sequence_length + self.prediction_horizon]

        if y.dim() == 2:
            y = y.unsqueeze(-1)

        # Final safeguard only. The processed input should already be complete
        # except structural NaNs, which are converted before tensor construction.
        if torch.isnan(x).any() or torch.isnan(y).any():
            x = torch.nan_to_num(x, nan=0.0)
            y = torch.nan_to_num(y, nan=0.0)

        return x, y, self.adjacency_matrix


class FullSequenceDataset(Dataset):
    def __init__(self, data, adjacency_matrix):
        self.data = torch.FloatTensor(data)
        self.adjacency_matrix = torch.FloatTensor(adjacency_matrix)

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return self.data, self.data, self.adjacency_matrix


# ==========================================
# DataProcessor Class
# ==========================================
class DataProcessor:

    def __init__(self, sequence_length=12, prediction_horizon=1, test_size=0.2, val_size=0.1):
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.test_size = test_size
        self.val_size = val_size

        self.scaler = StandardScaler()
        self.feature_names = None
        self.station_names = None
        self.time_index = None

        self.wq_features = [
            "WT", "pH", "DO", "CODMn",
            "NH3-N", "TP", "TN", "Chl-a"
        ]
        self.flow_cols = ["Inflow", "Outflow"]
        self.default_feature_names = self.wq_features + self.flow_cols

    # ------------------------------
    # Basic utilities
    # ------------------------------
    def safe_read_csv(self, path):
        for enc in ["utf-8-sig", "utf-8", "gbk", "gb2312", "latin1"]:
            try:
                return pd.read_csv(path, encoding=enc)
            except Exception:
                continue
        raise ValueError(f"Unable to read file: {path}")

    def _is_river_station(self, station):
        try:
            return int(station) <= 22
        except Exception:
            return False

    def _get_station_type_lists(self, stations):
        river_stations = [st for st in stations if self._is_river_station(st)]
        lake_stations = [st for st in stations if not self._is_river_station(st)]
        return river_stations, lake_stations

    def _ensure_required_columns(self, df, feature_names):
        required = ["Station_ID", "Date"] + feature_names
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"The processed data file is missing required columns: {missing}")
        return df

    def _prepare_processed_frame(self, df, feature_names):
        df = df.copy()
        df = self._ensure_required_columns(df, feature_names)

        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        if df["Date"].isna().any():
            bad_count = int(df["Date"].isna().sum())
            raise ValueError(f"Found {bad_count} rows with invalid sampling dates.")

        df = df.sort_values(["Station_ID", "Date"]).reset_index(drop=True)

        for col in feature_names:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    def _build_structural_mask(self, df, feature_names):
        river_stations, lake_stations = self._get_station_type_lists(self.station_names)
        structural_mask = pd.DataFrame(False, index=df.index, columns=feature_names)

        # River nodes: TN and Chl-a are structural invalid positions in this setup.
        if river_stations:
            river_mask = df["Station_ID"].isin(river_stations)
            for col in ["TN", "Chl-a"]:
                if col in feature_names:
                    structural_mask.loc[river_mask, col] = True

        # Lake nodes: inflow/outflow discharge are structural invalid positions in this setup.
        if lake_stations:
            lake_mask = df["Station_ID"].isin(lake_stations)
            for col in self.flow_cols:
                if col in feature_names:
                    structural_mask.loc[lake_mask, col] = True

        return structural_mask

    def _apply_structural_placeholders(self, df, feature_names):

        df = df.copy()
        structural_mask = self._build_structural_mask(df, feature_names)

        ordinary_missing = {}
        for col in feature_names:
            miss = df[col].isna() & (~structural_mask[col])
            if miss.any():
                ordinary_missing[col] = int(miss.sum())

        if ordinary_missing:
            raise ValueError(
                "Ordinary missing values remain in the processed input file. "
                "Please finish missing-value imputation before GAN training. "
                f"Missing counts: {ordinary_missing}"
            )

        for col in feature_names:
            df.loc[structural_mask[col] & df[col].isna(), col] = 0.0

        remaining = df[feature_names].isna().sum()
        remaining = remaining[remaining > 0]
        if len(remaining) > 0:
            raise ValueError(f"NaNs still remain after structural placeholder replacement: {remaining.to_dict()}")

        return df

    def _build_data_matrix_from_frame(self, df, feature_names, expected_months=None):
        """
        Build data matrix with shape:
            (num_stations, num_features, num_time_steps)
        """
        matrices = []

        for station in self.station_names:
            station_df = df[df["Station_ID"] == station].sort_values("Date")

            if expected_months is not None:
                observed_months = pd.DatetimeIndex(station_df["Date"].values)
                if len(station_df) != len(expected_months) or not observed_months.equals(pd.DatetimeIndex(expected_months)):
                    station_df = (
                        station_df.set_index("Date")
                        .reindex(expected_months)
                        .reset_index()
                        .rename(columns={"index": "Date"})
                    )
                    station_df["Station_ID"] = station

            vals = station_df[feature_names].values.T  # (F, T)
            matrices.append(vals)

        data_matrix = np.stack(matrices, axis=0)  # (N, F, T)

        if np.isnan(data_matrix).any():
            raise ValueError(
                "NaNs found after matrix construction. "
                "Check whether the processed CSV has complete non-structural values."
            )

        return data_matrix

    # ------------------------------
    # Main loading API
    # ------------------------------
    def load_processed_data(
        self,
        processed_train_file="original_data_processed_train.csv",
        adjacency_file="adjacency_matrix.csv",
        processed_test_file=None,
        processed_full_file=None,
        fit_scaler=True,
        feature_names=None
    ):

        feature_names = feature_names or self.default_feature_names
        self.feature_names = feature_names

        print(f"Loading processed training data: {processed_train_file}")
        df_train = self.safe_read_csv(processed_train_file)
        df_train = self._prepare_processed_frame(df_train, feature_names)

        self.station_names = df_train["Station_ID"].drop_duplicates().values
        print(f"Stations: {len(self.station_names)}")
        print(f"Features: {len(self.feature_names)}")
        print(f"Feature names: {self.feature_names}")

        if processed_full_file is not None:
            print(f"Checking processed full data: {processed_full_file}")
            df_full = self.safe_read_csv(processed_full_file)
            df_full = self._prepare_processed_frame(df_full, feature_names)
            print(f"Full processed data shape: {df_full.shape}")

        if processed_test_file is not None:
            print(f"Checking processed test data: {processed_test_file}")
            df_test = self.safe_read_csv(processed_test_file)
            df_test = self._prepare_processed_frame(df_test, feature_names)
            print(f"Test processed data shape: {df_test.shape}")

        train_months = pd.DatetimeIndex(sorted(df_train["Date"].drop_duplicates()))
        self.time_index = train_months
        print(f"Training time span: {train_months[0].strftime('%Y-%m')} to {train_months[-1].strftime('%Y-%m')}")
        print(f"Training time steps: {len(train_months)}")

        print("Applying structural placeholders for model input...")
        df_train_model = self._apply_structural_placeholders(df_train, feature_names)

        print("Constructing train tensor: stations x features x time...")
        data_matrix = self._build_data_matrix_from_frame(df_train_model, feature_names, expected_months=train_months)
        print(f"Data matrix shape before normalization: {data_matrix.shape}")

        print("Normalizing data...")
        if fit_scaler:
            data_matrix = self._normalize_data(data_matrix)
        else:
            data_matrix = self._transform_data(data_matrix)

        assert not np.isnan(data_matrix).any(), "Data contains NaNs after normalization."

        print("Loading adjacency matrix...")
        adjacency_matrix = self._load_adjacency_matrix(adjacency_file, self.station_names)

        return data_matrix, adjacency_matrix

    # Backward-compatible wrapper.
    # This lets old main.py calls still work, but raw inputs are ignored.
    def load_and_preprocess_data(
        self,
        adjacency_file="adjacency_matrix.csv",
        fit_scaler=True,
        fit_preprocess=False,
        k_folds=None,
        current_fold=0,
        strict_imputation=True,
        processed_train_file="original_data_processed_train.csv",
        processed_test_file="original_data_processed_test.csv",
        processed_full_file="original_data_processed_full.csv"
    ):
        print(
            "[Info] Raw-data preprocessing is disabled in this GAN-side DataProcessor. "
            "Reading preprocessed CSV files instead."
        )
        return self.load_processed_data(
            processed_train_file=processed_train_file,
            processed_test_file=processed_test_file,
            processed_full_file=processed_full_file,
            adjacency_file=adjacency_file,
            fit_scaler=fit_scaler
        )

    # ------------------------------
    # Scaler IO
    # ------------------------------
    def save_scaler(self, filepath):
        joblib.dump(self.scaler, filepath)
        print(f"Scaler saved to {filepath}")

    def load_scaler(self, filepath):
        self.scaler = joblib.load(filepath)
        print(f"Scaler loaded from {filepath}")

    # Kept only so old main.py will not break.
    # No preprocessing statistics are used in this GAN-only version.
    def save_preprocess_stats(self, filepath):
        print("[Info] No preprocess_stats are saved because preprocessing is now external.")

    def load_preprocess_stats(self, filepath):
        print("[Info] No preprocess_stats are loaded because preprocessing is now external.")

    # ------------------------------
    # Normalization / denormalization
    # ------------------------------
    def _normalize_data(self, data):
        """
        Feature-level global z-score normalization.

        Input:
            data: (N, F, T)

        Fitting shape:
            (N*T, F)
        """
        original_shape = data.shape
        data_reshaped = data.transpose(0, 2, 1).reshape(-1, original_shape[1])
        data_normalized = self.scaler.fit_transform(data_reshaped)
        data_normalized = data_normalized.reshape(original_shape[0], original_shape[2], original_shape[1]).transpose(0, 2, 1)
        return data_normalized

    def _transform_data(self, data):
        original_shape = data.shape
        data_reshaped = data.transpose(0, 2, 1).reshape(-1, original_shape[1])
        data_normalized = self.scaler.transform(data_reshaped)
        data_normalized = data_normalized.reshape(original_shape[0], original_shape[2], original_shape[1]).transpose(0, 2, 1)
        return data_normalized

    def inverse_transform(self, data):
        original_shape = data.shape
        data_reshaped = data.transpose(0, 2, 1).reshape(-1, original_shape[1])
        data_inverse = self.scaler.inverse_transform(data_reshaped)
        data_inverse = data_inverse.reshape(original_shape[0], original_shape[2], original_shape[1]).transpose(0, 2, 1)
        return data_inverse

    # ------------------------------
    # Adjacency matrix
    # ------------------------------
    def _load_adjacency_matrix(self, adjacency_file, stations):
        adj_df = pd.read_csv(adjacency_file, index_col=0)
        if adj_df.shape != (len(stations), len(stations)):
            raise ValueError("Adjacency size does not match the monitoring network.")
        adj_matrix = adj_df.to_numpy(dtype=float)
        if not np.isfinite(adj_matrix).all():
            raise ValueError("Adjacency contains invalid entries.")
        adj_matrix = (adj_matrix + adj_matrix.T) / 2
        np.fill_diagonal(adj_matrix, 1)
        adj_matrix = np.nan_to_num(adj_matrix, nan=0.0)
        return adj_matrix

    # ------------------------------
    # Data loaders
    # ------------------------------
    def create_data_loaders(self, data, adjacency_matrix, batch_size=32, random_sampling=True):
        dataset = WaterQualityDataset(
            data,
            adjacency_matrix,
            self.sequence_length,
            self.prediction_horizon,
            random_sampling=False
        )

        total_samples = len(dataset)
        test_size = int(total_samples * self.test_size)
        val_size = int(total_samples * self.val_size)
        train_size = total_samples - test_size - val_size

        if train_size <= 0:
            raise ValueError(
                f"Invalid split: train_size={train_size}, val_size={val_size}, test_size={test_size}, "
                f"total_samples={total_samples}."
            )

        indices = list(range(total_samples))
        train_indices = indices[:train_size]
        val_indices = indices[train_size: train_size + val_size]
        test_indices = indices[train_size + val_size:]

        train_dataset = torch.utils.data.Subset(dataset, train_indices)
        val_dataset = torch.utils.data.Subset(dataset, val_indices)
        test_dataset = torch.utils.data.Subset(dataset, test_indices)

        return (
            DataLoader(train_dataset, batch_size, shuffle=random_sampling),
            DataLoader(val_dataset, batch_size, shuffle=False),
            DataLoader(test_dataset, batch_size, shuffle=False)
        )

    def create_sequential_data_loader(self, data, adjacency_matrix, batch_size=32):
        dataset = WaterQualityDataset(data, adjacency_matrix, self.sequence_length, self.prediction_horizon, False)
        return DataLoader(dataset, batch_size=batch_size, shuffle=False)

    def create_full_sequence_loader(self, data, adjacency_matrix, batch_size=1):
        dataset = FullSequenceDataset(data, adjacency_matrix)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)

    def get_data_info(self):
        return {
            "feature_names": self.feature_names,
            "station_names": self.station_names,
            "time_index": list(self.time_index) if self.time_index is not None else None,
            "num_features": len(self.feature_names) if self.feature_names is not None else 0,
            "num_stations": len(self.station_names) if self.station_names is not None else 0
        }
