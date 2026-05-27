import numpy as np
import pandas as pd


STATE_COLUMNS = ["ECI_X", "ECI_Y", "ECI_Z", "ECI_VX", "ECI_VY", "ECI_VZ"]
MEAN_COLUMNS = [
    "X_subtracted_mean",
    "Y_subtracted_mean",
    "Z_subtracted_mean",
    "VX_subtracted_mean",
    "VY_subtracted_mean",
    "VZ_subtracted_mean",
]
RESIDUAL_COLUMNS = ["X_res", "Y_res", "Z_res", "VX_res", "VY_res", "VZ_res"]


def load_and_process_residual_data(file_path, config=None):
    """Load reference orbit states and residual states from a CSV file."""
    data = pd.read_csv(file_path)
    data["UTC"] = pd.to_datetime(
        data["UTC"],
        format="%Y-%m-%d %H:%M:%S",
        utc=True,
        errors="coerce",
    )
    data = data.dropna(subset=["UTC"]).reset_index(drop=True)

    required_columns = ["UTC"] + MEAN_COLUMNS + RESIDUAL_COLUMNS
    missing_columns = [col for col in required_columns if col not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    reference_data = data[MEAN_COLUMNS].copy()
    reference_data.columns = STATE_COLUMNS

    residual_data = data[RESIDUAL_COLUMNS].copy()
    residual_data.columns = STATE_COLUMNS

    return {
        "residual_data": residual_data,
        "reference_data": reference_data,
        "datetime_objects": data["UTC"].tolist(),
        "original_data": data,
    }


def average_orbit_residual_with_period(data, config):
    """Legacy residual computation based on a fixed orbital period."""
    orbit_period = config.get("orbit_period")
    orbit_times = config.get("orbit_times")
    group_size = orbit_period * orbit_times
    all_residual = {}

    for channel in config.get("phy_channels"):
        data_col = data[channel]
        num_groups = len(data_col) // group_size
        data_col = data_col[:num_groups * group_size]

        piecewise_average_chunks = []
        for i in range(0, len(data_col), group_size):
            group_data = data_col.iloc[i:i + group_size]
            num_orbits_in_group = len(group_data) // orbit_period
            valid_group_data = group_data.iloc[:num_orbits_in_group * orbit_period]
            reshaped = valid_group_data.values.reshape(num_orbits_in_group, orbit_period)
            local_avg = reshaped.mean(axis=0)
            piecewise_average_chunks.append(np.tile(local_avg, num_orbits_in_group))

        concatenated = np.concatenate(piecewise_average_chunks) if piecewise_average_chunks else np.array([])
        full_avg_seq = pd.Series(concatenated, index=data_col.index[:len(concatenated)])
        all_residual[channel] = data_col.sub(full_avg_seq, fill_value=0)

    return pd.DataFrame(all_residual)


def average_orbit_residual(data, config):
    """Legacy residual computation grouped by relative orbit index."""
    k = config.get("orbit_times")
    phy_channels = config.get("phy_channels")

    first_orbit = data["Absolute_Orbit"].iloc[0]
    data = data[data["Absolute_Orbit"] != first_orbit].reset_index(drop=True)

    period = 175
    unique_orbits = sorted(data["Absolute_Orbit"].unique())
    num_cycles = len(unique_orbits) // period
    orbits_to_process = unique_orbits[:num_cycles * period]
    data = data[data["Absolute_Orbit"].isin(orbits_to_process)]

    min_len = data["Absolute_Orbit"].value_counts().min()
    data["orbit_seq"] = data.groupby("Absolute_Orbit").cumcount()
    data = data[data["orbit_seq"] < min_len]

    orbit_map = {orbit: i for i, orbit in enumerate(orbits_to_process)}
    data["cycle_idx"] = data["Absolute_Orbit"].map(orbit_map) // period
    data["relative_orbit_idx"] = data["Absolute_Orbit"].map(orbit_map) % period
    data["k_group_idx"] = data["cycle_idx"] // k

    grouping_cols = ["k_group_idx", "relative_orbit_idx", "orbit_seq"]
    k_group_means = data.groupby(grouping_cols)[phy_channels].transform("mean")
    return data[phy_channels] - k_group_means


def timestamp_process(data, config):
    """Convert the configured timestamp column to POSIX seconds."""
    time_col = config.get("time_column")
    return pd.to_datetime(data[time_col], format="%Y-%m-%d %H:%M:%S", utc=True).astype("int64") // 10**9


def merge_datas(paths):
    """Merge CSV files by UTC and keep the first row for duplicate timestamps."""
    if not paths:
        return None

    combined_df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    combined_df["UTC"] = pd.to_datetime(
        combined_df["UTC"],
        format="%Y-%m-%d %H:%M:%S",
        utc=True,
        errors="coerce",
    )
    combined_df = combined_df.dropna(subset=["UTC"]).sort_values(by="UTC", ascending=True)
    return combined_df.drop_duplicates(subset=["UTC"], keep="first").reset_index(drop=True)


def load_and_process_eci_data(file_path, config=None):
    """Compatibility wrapper for older code paths."""
    return load_and_process_residual_data(file_path, config)
