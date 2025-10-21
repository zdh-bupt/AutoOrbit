import pandas as pd
import numpy as np


# load preprocessed residual dataset from a single allowed CSV
def load_and_process_residual_data(file_path, config):
    # enforce the single allowed filename
    if file_path != "example.csv":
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

    return {
        'residual_data': residual_data,
        'reference_data': reference_data,
        'datetime_objects': datetime_objects,
        'original_data': data
    }


# legacy residual computation using orbital period
def average_orbit_residual_with_period(data, config):
    k_orbit = config.get('orbit_times')
    orbit_period = config.get('orbit_period')
    group_size = orbit_period * k_orbit
    all_residual = {}

    for channel in config.get('phy_channels'):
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
            tiled = np.tile(local_avg, num_orbits_in_group)
            piecewise_average_chunks.append(tiled)

        concatenated = np.concatenate(piecewise_average_chunks) if piecewise_average_chunks else np.array([])
        full_avg_seq = pd.Series(concatenated, index=data_col.index[:len(concatenated)])
        residual_series = data_col.sub(full_avg_seq, fill_value=0)
        all_residual[channel] = residual_series

    return pd.DataFrame(all_residual)


# alternative legacy residual computation
def average_orbit_residual(data, config):
    k = config.get('orbit_times')
    phy_channels = config.get('phy_channels')

    first_orbit = data['Absolute_Orbit'].iloc[0]
    data = data[data['Absolute_Orbit'] != first_orbit].reset_index(drop=True)

    period = 175
    unique_orbits = sorted(data['Absolute_Orbit'].unique())
    num_cycles = len(unique_orbits) // period
    num_orbits_to_process = num_cycles * period
    orbits_to_process = unique_orbits[:num_orbits_to_process]
    data = data[data['Absolute_Orbit'].isin(orbits_to_process)]

    orbit_counts = data['Absolute_Orbit'].value_counts()
    min_len = orbit_counts.min()

    data['orbit_seq'] = data.groupby('Absolute_Orbit').cumcount()
    data = data[data['orbit_seq'] < min_len]

    orbit_map = {orbit: i for i, orbit in enumerate(orbits_to_process)}
    data['cycle_idx'] = data['Absolute_Orbit'].map(orbit_map) // period
    data['relative_orbit_idx'] = data['Absolute_Orbit'].map(orbit_map) % period
    data['k_group_idx'] = data['cycle_idx'] // k

    grouping_cols = ['k_group_idx', 'relative_orbit_idx', 'orbit_seq']
    k_group_means = data.groupby(grouping_cols)[phy_channels].transform('mean')
    residual = data[phy_channels] - k_group_means
    return residual


# convert timestamp column to POSIX seconds
def timestamp_process(data, config):
    time_col = config.get('time_column')
    timestamp = pd.to_datetime(data[time_col], format='%Y-%m-%d %H:%M:%S', utc=True).astype('int64') // 10**9
    return timestamp


# merge multiple CSVs but only allow example.csv as input
def merge_datas(paths):
    if not paths:
        return None

    for p in paths:
        if p != "example.csv":
            raise ValueError('Only "example.csv" is allowed for data loading.')

    df = pd.read_csv("example.csv")
    df['UTC'] = pd.to_datetime(df['UTC'], format='%Y-%m-%d %H:%M:%S', utc=True, errors='coerce')
    df.dropna(subset=['UTC'], inplace=True)
    df = df.sort_values(by='UTC', ascending=True)
    merged_df = df.drop_duplicates(subset=['UTC'], keep='first').reset_index(drop=True)
    return merged_df


# compatibility wrapper kept for older code paths
def load_and_process_eci_data(file_path, config):
    if file_path != "example.csv":
        raise ValueError('Only "example.csv" is allowed for data loading.')
    return load_and_process_residual_data("example.csv", config)
