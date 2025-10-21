import pandas as pd
import numpy as np


def load_and_process_residual_data(file_path, config):
    """加载预处理好的残差数据文件

    Args:
        file_path: 残差数据文件路径 (2018_res_eci.csv)
        config: 配置参数

    Returns:
        dict: 包含残差数据、参考轨道数据和时间信息的字典
    """
    print(f"📊 加载预处理残差数据: {file_path}")

    # 读取数据
    data = pd.read_csv(file_path)
    print(f"原始数据点数: {len(data)}")

    # 解析时间
    data['UTC'] = pd.to_datetime(data['UTC'], format='%Y-%m-%d %H:%M:%S', utc=True, errors='coerce')
    data = data.dropna(subset=['UTC']).reset_index(drop=True)
    print(f"有效数据点数: {len(data)}")

    # 定义列名映射
    mean_columns = ['X_subtracted_mean', 'Y_subtracted_mean', 'Z_subtracted_mean',
                    'VX_subtracted_mean', 'VY_subtracted_mean', 'VZ_subtracted_mean']
    residual_columns = ['X_res', 'Y_res', 'Z_res', 'VX_res', 'VY_res', 'VZ_res']

    # 检查必要的列是否存在
    required_columns = ['UTC'] + mean_columns + residual_columns
    missing_columns = [col for col in required_columns if col not in data.columns]
    if missing_columns:
        raise ValueError(f"数据文件缺少必要列: {missing_columns}")

    # 提取参考轨道数据（平均轨道）
    reference_data = data[mean_columns].copy()
    reference_data.columns = ['ECI_X', 'ECI_Y', 'ECI_Z', 'ECI_VX', 'ECI_VY', 'ECI_VZ']

    # 提取残差数据
    residual_data = data[residual_columns].copy()
    residual_data.columns = ['ECI_X', 'ECI_Y', 'ECI_Z', 'ECI_VX', 'ECI_VY', 'ECI_VZ']

    # 保存时间信息
    datetime_objects = data['UTC'].tolist()

    print(f"✅ 数据加载完成")
    print(f"   参考轨道形状: {reference_data.shape}")
    print(f"   残差数据形状: {residual_data.shape}")
    print(f"   时间点数: {len(datetime_objects)}")
    print(f"   参考轨道范围: X[{reference_data['ECI_X'].min():.2f}, {reference_data['ECI_X'].max():.2f}]")
    print(f"   残差范围: X[{residual_data['ECI_X'].min():.2f}, {residual_data['ECI_X'].max():.2f}]")

    return {
        'residual_data': residual_data,
        'reference_data': reference_data,
        'datetime_objects': datetime_objects,
        'original_data': data
    }


def average_orbit_residual_with_period(data, config):
    """基于轨道周期计算残差的方法 - 保留用于兼容性，但不再使用"""
    print("⚠️  警告: 此函数已废弃，请使用预处理好的残差数据")
    all_residual = {}
    orbit_period = config.get('orbit_period')
    orbit_times = config.get('orbit_times')
    group_size = orbit_period * orbit_times

    for channel in config.get('phy_channels'):
        data_col = data[channel]

        num_groups = len(data_col) // group_size
        data_col = data_col[:num_groups * group_size]

        piecewise_average_chunks = []

        for i in range(0, len(data_col), group_size):
            group_data = data_col.iloc[i:i + group_size]
            num_orbits_in_group = len(group_data) // orbit_period

            valid_group_data = group_data.iloc[:num_orbits_in_group * orbit_period]
            reshaped_data = valid_group_data.values.reshape(num_orbits_in_group, orbit_period)

            local_orbit_avg = reshaped_data.mean(axis=0)
            tiled_avg_chunk = np.tile(local_orbit_avg, num_orbits_in_group)

            piecewise_average_chunks.append(tiled_avg_chunk)

        full_average_sequence = pd.Series(
            np.concatenate(piecewise_average_chunks),
            index=data_col.index[:len(np.concatenate(piecewise_average_chunks))]
        )
        residual_series = data_col.sub(full_average_sequence, fill_value=0)

        all_residual[channel] = residual_series

    all_residual = pd.DataFrame(all_residual)
    return all_residual


def average_orbit_residual(data, config):
    """另一种残差计算方法 - 保留用于兼容性，但不再使用"""
    print("⚠️  警告: 此函数已废弃，请使用预处理好的残差数据")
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


def timestamp_process(data, config):
    """时间戳处理"""
    time_col = config.get('time_column')
    timestamp = pd.to_datetime(data[time_col], format='%Y-%m-%d %H:%M:%S', utc=True).astype('int64') // 10 ** 9
    return timestamp


def merge_datas(paths):
    """合并多个数据文件"""
    list_of_dfs = []
    for path in paths:
        try:
            df = pd.read_csv(path)
            list_of_dfs.append(df)
        except FileNotFoundError:
            print(f'File {path} not found.')
            continue
        except Exception as e:
            print(e)
            continue
    if not list_of_dfs:
        print('No data found.')
        return None

    combined_df = pd.concat(list_of_dfs, ignore_index=True)
    combined_df['UTC'] = pd.to_datetime(combined_df['UTC'], format='%Y-%m-%d %H:%M:%S', utc=True, errors='coerce')
    combined_df.dropna(subset=['UTC'], inplace=True)
    combined_df = combined_df.sort_values(by='UTC', ascending=True)
    merged_df = combined_df.drop_duplicates(subset=['UTC'], keep='first')
    merged_df = merged_df.reset_index(drop=True)
    return merged_df


# 保留原函数名用于兼容性
def load_and_process_eci_data(file_path, config):
    """兼容性函数 - 重定向到新的数据加载函数"""
    print("⚠️  使用兼容模式，建议更新到 load_and_process_residual_data")
    return load_and_process_residual_data(file_path, config)


if __name__ == '__main__':
    import yaml

    # 测试代码
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    # 测试新的数据加载函数
    result = load_and_process_residual_data("../data/2018_res_eci.csv", cfg.get("preprocess"))

    # 检查数据质量
    print("\n📊 数据质量检查:")
    print(f"残差数据统计:")
    print(result['residual_data'].describe())
    print(f"\n参考轨道统计:")
    print(result['reference_data'].describe())

    # 保存处理后的数据用于检查
    result['residual_data'].to_csv("processed_residual.csv", index=False)
    result['reference_data'].to_csv("processed_reference.csv", index=False)