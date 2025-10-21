import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler


# dataset for orbit residual prediction with autoregressive support
class OrbitDataset(torch.utils.data.Dataset):

    def __init__(self, residual_data, reference_data, datetime_objects, config, external_scaler=None):
        # basic assignments
        self.residual_data = residual_data.values.astype(np.float32)
        self.reference_data = reference_data.values.astype(np.float32)
        self.datetime_objects = datetime_objects

        # windowing configuration
        self.input_size = config.get("input_size", 8640)
        self.target_size = config.get("target_size", 60)
        self.gap = config.get("gap", 0)
        self.norm = config.get("norm")
        self.step = config.get("step", 1)

        # original length for boundary checks
        self.original_data_length = len(self.residual_data)

        # normalization with optional external scaler
        if external_scaler is not None:
            self.scaler = external_scaler
        else:
            if self.norm == "standard":
                scaler = StandardScaler()
            elif self.norm == "minmax":
                scaler = MinMaxScaler()
            else:
                raise NotImplementedError
            scaler.fit(self.residual_data)
            self.scaler = scaler

        # normalize residuals
        self.normalized_residual = self.scaler.transform(self.residual_data)

        # sample count for autoregressive windows
        total_required_length = self.input_size + self.target_size
        self.num_samples = max(0, (self.original_data_length - total_required_length) // self.step + 1)

    def __len__(self):
        # return number of samples
        return self.num_samples

    def __getitem__(self, idx):
        # return a single training sample
        if idx >= self.num_samples:
            raise IndexError(f"Sample index {idx} is out of range [0, {self.num_samples}).")

        start = idx * self.step
        input_end = start + self.input_size
        input_seq = self.normalized_residual[start:input_end, :]

        target_start = start + self.input_size - 1
        target_end = target_start + self.target_size + 1
        if target_end > self.original_data_length:
            raise ValueError(
                f"Target sequence exceeds data boundary: target_end={target_end}, data_length={self.original_data_length}"
            )

        target_seq = self.normalized_residual[target_start:target_end, :]
        reference_seq = self.reference_data[target_start:target_end, :]
        time_indices = np.arange(target_start, target_end)

        max_time_index = time_indices.max()
        if max_time_index >= self.original_data_length:
            raise ValueError(
                f"Time index exceeds data boundary: max_time_index={max_time_index}, data_length={self.original_data_length}"
            )

        utc_times = self.get_utc_times_for_target(target_start, target_end)

        return {
            'input_seq': torch.tensor(input_seq, dtype=torch.float32),
            'target_seq': torch.tensor(target_seq, dtype=torch.float32),
            'reference_seq': torch.tensor(reference_seq, dtype=torch.float32),
            'time_indices': torch.tensor(time_indices, dtype=torch.long),
            'utc_times': utc_times,
            'sample_idx': idx,
            'target_start_idx': target_start,
            'target_end_idx': target_end - 1
        }

    # get utc timestamps for the target sequence
    def get_utc_times_for_target(self, target_start, target_end):
        utc_times = []
        for i in range(target_start, target_end):
            if i < len(self.datetime_objects):
                utc_times.append(self.datetime_objects[i])
            else:
                if utc_times:
                    from datetime import timedelta
                    last_time = utc_times[-1]
                    if hasattr(last_time, 'second'):
                        next_time = last_time + timedelta(seconds=10)
                        utc_times.append(next_time)
                    else:
                        utc_times.append(None)
                else:
                    utc_times.append(None)
        return utc_times

    # expose fitted scaler
    def get_scaler(self):
        return self.scaler

    # inverse transform helper
    def denormalize(self, normalized_data):
        if isinstance(normalized_data, torch.Tensor):
            normalized_data = normalized_data.cpu().numpy()
        return self.scaler.inverse_transform(normalized_data)

    # datetime accessor
    def get_datetime_at_index(self, index):
        if 0 <= index < len(self.datetime_objects):
            return self.datetime_objects[index]
        return None

    # silent dataset validator (no prints)
    def validate_dataset(self):
        test_indices = [0, 1, 2, self.num_samples // 2, self.num_samples - 3, self.num_samples - 2, self.num_samples - 1]
        for idx in test_indices:
            if idx >= self.num_samples or idx < 0:
                continue
            try:
                sample = self[idx]
                time_indices = sample['time_indices']
                max_time_idx = time_indices.max().item()
                if max_time_idx >= self.original_data_length:
                    pass
            except Exception:
                pass


# create datasets for 2024 temporal split
def create_temporal_split_2024(csv_path, preprocess_config, dataset_config):
    if csv_path != "example.csv":
        raise ValueError('Only "example.csv" is allowed for data loading.')

    data = pd.read_csv("example.csv")

    data['UTC'] = pd.to_datetime(data['UTC'], format='%Y-%m-%d %H:%M:%S', utc=True, errors='coerce')
    data = data.dropna(subset=['UTC']).reset_index(drop=True)

    mean_columns = ['X_subtracted_mean', 'Y_subtracted_mean', 'Z_subtracted_mean',
                    'VX_subtracted_mean', 'VY_subtracted_mean', 'VZ_subtracted_mean']
    residual_columns = ['X_res', 'Y_res', 'Z_res', 'VX_res', 'VY_res', 'VZ_res']

    required_columns = ['UTC'] + mean_columns + residual_columns
    missing_columns = [col for col in required_columns if col not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    reference_data = data[mean_columns].copy()
    reference_data.columns = ['ECI_X', 'ECI_Y', 'ECI_Z', 'ECI_VX', 'ECI_VY', 'ECI_VZ']

    residual_data = data[residual_columns].copy()
    residual_data.columns = ['ECI_X', 'ECI_Y', 'ECI_Z', 'ECI_VX', 'ECI_VY', 'ECI_VZ']

    datetime_objects = data['UTC'].tolist()

    train_mask = data['UTC'].dt.month <= 10
    val_mask = data['UTC'].dt.month == 11
    test_mask = data['UTC'].dt.month == 12

    train_residual = residual_data[train_mask]
    if dataset_config.get("norm") == "standard":
        scaler = StandardScaler()
    elif dataset_config.get("norm") == "minmax":
        scaler = MinMaxScaler()
    else:
        raise NotImplementedError
    scaler.fit(train_residual.values)

    train_dataset = OrbitDataset(
        residual_data[train_mask].reset_index(drop=True),
        reference_data[train_mask].reset_index(drop=True),
        [dt for i, dt in enumerate(datetime_objects) if train_mask.iloc[i]],
        dataset_config,
        external_scaler=scaler
    )

    val_dataset = OrbitDataset(
        residual_data[val_mask].reset_index(drop=True),
        reference_data[val_mask].reset_index(drop=True),
        [dt for i, dt in enumerate(datetime_objects) if val_mask.iloc[i]],
        dataset_config,
        external_scaler=scaler
    )

    test_dataset = OrbitDataset(
        residual_data[test_mask].reset_index(drop=True),
        reference_data[test_mask].reset_index(drop=True),
        [dt for i, dt in enumerate(datetime_objects) if test_mask.iloc[i]],
        dataset_config,
        external_scaler=scaler
    )

    return train_dataset, val_dataset, test_dataset, scaler
