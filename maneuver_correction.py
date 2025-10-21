import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import re
import os
import warnings
from sklearn.preprocessing import StandardScaler
from astropy import units as u
from poliastro.bodies import Earth
from poliastro.twobody import Orbit
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp

warnings.filterwarnings('ignore')


# adapter for converting between tensors and poliastro
class OrbitCalculator:
    def __init__(self):
        pass

    # convert PyTorch tensors to poliastro vectors
    @staticmethod
    def tensor_to_poliastro(pos_tensor, vel_tensor):
        pos_np = pos_tensor.detach().cpu().numpy() / 1000
        vel_np = vel_tensor.detach().cpu().numpy() / 1000
        r = pos_np * u.km
        v = vel_np * u.km / u.s
        return r, v

    # convert poliastro vectors to PyTorch tensors
    @staticmethod
    def poliastro_to_tensor(r_vec, v_vec, device):
        pos_tensor = torch.tensor(r_vec.value * 1000, device=device, dtype=torch.float32)
        vel_tensor = torch.tensor(v_vec.value * 1000, device=device, dtype=torch.float32)
        return pos_tensor, vel_tensor

    # compute classical orbital elements from ECI state
    @staticmethod
    def compute_orbital_elements_from_eci(r_eci_km, v_eci_kms):
        try:
            r = r_eci_km * u.km
            v = v_eci_kms * u.km / u.s
            orbit = Orbit.from_vectors(Earth, r, v)
            return (
                orbit.a.to(u.km).value,
                orbit.ecc.value,
                orbit.inc.to(u.deg).value,
                orbit.raan.to(u.deg).value,
                orbit.argp.to(u.deg).value,
                orbit.nu.to(u.deg).value
            )
        except Exception:
            return (7065.0, 0.001, 98.2, 0.0, 0.0, 0.0)

    # convert classical orbital elements back to ECI state
    @staticmethod
    def orbital_elements_to_cartesian_eci(a_km, e, i_deg, Omega_deg, omega_deg, nu_deg):
        try:
            orbit = Orbit.from_classical(
                Earth,
                a_km * u.km,
                e * u.one,
                i_deg * u.deg,
                Omega_deg * u.deg,
                omega_deg * u.deg,
                nu_deg * u.deg
            )
            r_vec = orbit.r.to(u.km).value
            v_vec = orbit.v.to(u.km / u.s).value
            return r_vec, v_vec
        except Exception:
            return np.array([7065.0, 0.0, 0.0]), np.array([0.0, 7.5, 0.0])


# data manager for maneuver-related resources
class ManeuverDataManager:
    def __init__(self, res_data_file, man_data_file, max_time_diff_hours=24, validation_month=12):
        self.res_data_file = res_data_file
        self.man_data_file = man_data_file
        self.max_time_diff_hours = max_time_diff_hours
        self.validation_month = validation_month
        self.quality_segments = []
        self.man_maneuvers = []
        self.matched_pairs = []
        self.orbital_states_dict = {}
        self.true_residuals_dict = {}
        self._preload_data_optimized()

    # preload and filter data around the validation month
    def _preload_data_optimized(self):
        self._load_quality_data_filtered()
        self._load_maneuver_data_filtered()
        self._match_quality_with_maneuvers()
        self._preload_reference_orbital_states_filtered()
        self._preload_true_residuals()

    # load quality segments with month filter
    def _load_quality_data_filtered(self):
        try:
            df = pd.read_csv("example.csv")
            df['UTC'] = pd.to_datetime(df['UTC'], utc=True)
            if 'Quality' not in df.columns:
                return
            start_month = max(1, self.validation_month - 1)
            end_month = min(12, self.validation_month + 1)
            month_filter = (df['UTC'].dt.month >= start_month) & (df['UTC'].dt.month <= end_month)
            df_filtered = df[month_filter].reset_index(drop=True)
            maneuver_mask = df_filtered['Quality'] == 'DEGRADED-MANOEUVRE'
            in_maneuver = False
            start_idx = None
            for i, is_maneuver in enumerate(maneuver_mask):
                if is_maneuver and not in_maneuver:
                    start_idx = i
                    in_maneuver = True
                elif not is_maneuver and in_maneuver:
                    end_idx = i - 1
                    segment = {
                        'start_time': df_filtered.iloc[start_idx]['UTC'],
                        'end_time': df_filtered.iloc[end_idx]['UTC'],
                        'start_idx': start_idx,
                        'end_idx': end_idx,
                        'duration_seconds': (end_idx - start_idx + 1) * 10
                    }
                    self.quality_segments.append(segment)
                    in_maneuver = False
            if in_maneuver and start_idx is not None:
                end_idx = len(df_filtered) - 1
                segment = {
                    'start_time': df_filtered.iloc[start_idx]['UTC'],
                    'end_time': df_filtered.iloc[end_idx]['UTC'],
                    'start_idx': start_idx,
                    'end_idx': end_idx,
                    'duration_seconds': (end_idx - start_idx + 1) * 10
                }
                self.quality_segments.append(segment)
        except Exception:
            pass

    # load maneuver accelerations with month filter
    def _load_maneuver_data_filtered(self):
        try:
            with open("example.csv", 'r') as f:
                lines = f.readlines()
            data_lines = lines[1:]
            for line in data_lines:
                line = line.strip()
                if not line:
                    continue
                pattern = r'(\d{4}/\d{2}/\d{2}-\d{2}:\d{2}:\d{2}\.\d{3})\s+(.*?)\s+([01])\s*$'
                match = re.match(pattern, line)
                if not match:
                    continue
                time_str = match.group(1)
                flag = int(match.group(3))
                if flag != 1:
                    continue
                try:
                    time_obj = datetime.strptime(time_str, '%Y/%m/%d-%H:%M:%S.%f')
                    time_obj = time_obj.replace(tzinfo=pd.Timestamp.utcnow().tz)
                    if not (self.validation_month - 1 <= time_obj.month <= self.validation_month + 1):
                        continue
                except Exception:
                    continue
                acc_data = match.group(2).strip()
                acc_data_clean = acc_data.replace('D', 'E')
                pattern_acc = r'([+-]?\d+\.\d+E[+-]?\d+)'
                matches = re.findall(pattern_acc, acc_data_clean)
                if len(matches) == 3:
                    acc_r = float(matches[0])
                    acc_a = float(matches[1])
                    acc_c = float(matches[2])
                    self.man_maneuvers.append({
                        'start_time': time_obj,
                        'acc_rac': np.array([acc_r, acc_a, acc_c])
                    })
        except Exception:
            pass

    # match quality segments with maneuver entries
    def _match_quality_with_maneuvers(self):
        for quality_seg in self.quality_segments:
            reference_time = quality_seg['start_time']
            best_match = None
            min_time_diff = float('inf')
            for man in self.man_maneuvers:
                man_time = man['start_time']
                if reference_time.tzinfo is None:
                    reference_time = reference_time.replace(tzinfo=pd.Timestamp.utcnow().tz)
                if man_time.tzinfo is None:
                    man_time = man_time.replace(tzinfo=pd.Timestamp.utcnow().tz)
                time_diff = abs((reference_time - man_time).total_seconds())
                if time_diff < self.max_time_diff_hours * 3600 and time_diff < min_time_diff:
                    min_time_diff = time_diff
                    best_match = man
            if best_match:
                self.matched_pairs.append({
                    'quality_segment': quality_seg,
                    'man_start_time': best_match['start_time'],
                    'acceleration': best_match['acc_rac'],
                    'time_diff_minutes': min_time_diff / 60
                })

    # preload reference orbital states for the validation month
    def _preload_reference_orbital_states_filtered(self):
        try:
            df = pd.read_csv("example.csv")
            df['UTC'] = pd.to_datetime(df['UTC'], utc=True)
            month_filter = df['UTC'].dt.month == self.validation_month
            df_filtered = df[month_filter]
            for _, row in df_filtered.iterrows():
                time_key = row['UTC']
                state = np.array([
                    row['X_subtracted_mean'],
                    row['Y_subtracted_mean'],
                    row['Z_subtracted_mean'],
                    row['VX_subtracted_mean'],
                    row['VY_subtracted_mean'],
                    row['VZ_subtracted_mean']
                ])
                self.orbital_states_dict[time_key] = state
        except Exception:
            pass

    # preload true residuals for evaluation reference
    def _preload_true_residuals(self):
        try:
            df = pd.read_csv("example.csv")
            df['UTC'] = pd.to_datetime(df['UTC'], utc=True)
            month_filter = df['UTC'].dt.month == self.validation_month
            df_filtered = df[month_filter]
            residual_columns = ['X_res', 'Y_res', 'Z_res', 'VX_res', 'VY_res', 'VZ_res']
            for _, row in df_filtered.iterrows():
                time_key = row['UTC']
                true_residual = np.array([row[col] for col in residual_columns])
                self.true_residuals_dict[time_key] = true_residual
        except Exception:
            pass

    # get nearest reference orbital state
    def get_reference_orbital_state(self, target_time):
        if not self.orbital_states_dict:
            return self._get_default_leo_state()
        if hasattr(target_time, 'tzinfo') and target_time.tzinfo is None:
            target_time = target_time.replace(tzinfo=pd.Timestamp.utcnow().tz)
        time_keys = list(self.orbital_states_dict.keys())
        time_diffs = []
        for t in time_keys:
            if hasattr(t, 'tzinfo') and t.tzinfo is None:
                t = t.replace(tzinfo=pd.Timestamp.utcnow().tz)
            time_diffs.append(abs((t - target_time).total_seconds()))
        min_idx = np.argmin(time_diffs)
        if time_diffs[min_idx] > 300:
            return self._get_default_leo_state()
        return self.orbital_states_dict[time_keys[min_idx]]

    # get true residual at a specific time
    def get_true_residual_at_time(self, target_time):
        if not self.true_residuals_dict:
            return None
        if hasattr(target_time, 'tzinfo') and target_time.tzinfo is None:
            target_time = target_time.replace(tzinfo=pd.Timestamp.utcnow().tz)
        time_keys = list(self.true_residuals_dict.keys())
        time_diffs = []
        for t in time_keys:
            if hasattr(t, 'tzinfo') and t.tzinfo is None:
                t = t.replace(tzinfo=pd.Timestamp.utcnow().tz)
            time_diffs.append(abs((t - target_time).total_seconds()))
        min_idx = np.argmin(time_diffs)
        if time_diffs[min_idx] > 30:
            return None
        return self.true_residuals_dict[time_keys[min_idx]]

    # default LEO state fallback
    def _get_default_leo_state(self):
        alt = 693e3
        r = 6371e3 + alt
        v = np.sqrt(3.986004418e14 / r)
        return np.array([r, 0, 0, 0, v, 0])

    # check if a timestamp is inside a maneuver segment
    def check_maneuver_at_time(self, target_time):
        if hasattr(target_time, 'tzinfo') and target_time.tzinfo is None:
            target_time = target_time.replace(tzinfo=pd.Timestamp.utcnow().tz)
        for pair in self.matched_pairs:
            quality_seg = pair['quality_segment']
            start_time = quality_seg['start_time']
            end_time = quality_seg['end_time']
            if hasattr(start_time, 'tzinfo') and start_time.tzinfo is None:
                start_time = start_time.replace(tzinfo=pd.Timestamp.utcnow().tz)
            if hasattr(end_time, 'tzinfo') and end_time.tzinfo is None:
                end_time = end_time.replace(tzinfo=pd.Timestamp.utcnow().tz)
            if start_time <= target_time <= end_time:
                return {
                    'is_maneuver': True,
                    'acceleration': pair['acceleration'],
                    'man_start_time': pair['man_start_time'],
                    'segment': quality_seg
                }
        return {'is_maneuver': False}


# worker that always keeps corrected residuals
def _dual_path_correction_worker(args):
    predicted_residual, reference_residual, current_time, maneuver_info, scaler, orbit_calculator, data_manager = args
    try:
        reference_state = data_manager.get_reference_orbital_state(current_time)
        if scaler is not None:
            predicted_residual_np = predicted_residual.numpy().reshape(1, -1)
            reference_residual_np = reference_residual.numpy().reshape(1, -1)
            denorm_predicted = scaler.inverse_transform(predicted_residual_np)[0]
            denorm_reference = scaler.inverse_transform(reference_residual_np)[0]
        else:
            denorm_predicted = predicted_residual.numpy()
            denorm_reference = reference_residual.numpy()
        predicted_state = reference_state + denorm_predicted
        acc_rac = maneuver_info['acceleration']
        man_start_time = maneuver_info['man_start_time']
        if hasattr(man_start_time, 'tzinfo') and man_start_time.tzinfo is None:
            man_start_time = man_start_time.replace(tzinfo=pd.Timestamp.utcnow().tz)
        if hasattr(current_time, 'tzinfo') and current_time.tzinfo is None:
            current_time = current_time.replace(tzinfo=pd.Timestamp.utcnow().tz)
        time_elapsed = abs((current_time - man_start_time).total_seconds())
        corrected_residual = _apply_six_elements_correction_worker(
            predicted_state, acc_rac, time_elapsed, reference_state, denorm_predicted,
            pos_threshold=float('inf'),
            vel_threshold=float('inf'),
            orbit_calculator=orbit_calculator
        )
        if corrected_residual is not None:
            if scaler is not None:
                corrected_residual_norm = scaler.transform(corrected_residual.reshape(1, -1))[0]
                return torch.tensor(corrected_residual_norm, dtype=torch.float32), {'should_use_correction': True}
            else:
                return torch.tensor(corrected_residual, dtype=torch.float32), {'should_use_correction': True}
    except Exception:
        pass
    return None, {'should_use_correction': False}


# deprecated improvement gating (kept for compatibility)
def _evaluate_dual_path_improvement(reference_pred, modified_pred, corrected_pred, current_time, data_manager):
    return {'should_use_correction': True}


# apply correction in six-elements space
def _apply_six_elements_correction_worker(current_state, acc_rac, time_elapsed, reference_state, original_residual,
                                          pos_threshold, vel_threshold, orbit_calculator):
    try:
        r_km = current_state[:3] / 1000
        v_kms = current_state[3:6] / 1000
        current_elements = orbit_calculator.compute_orbital_elements_from_eci(r_km, v_kms)
        delta_v_rac_kms = acc_rac * time_elapsed
        delta_elements = _compute_simplified_element_changes_worker(
            current_elements, delta_v_rac_kms, current_state
        )
        corrected_r_km, corrected_v_kms = orbit_calculator.orbital_elements_to_cartesian_eci(*(
            np.array(current_elements) + delta_elements
        ))
        corrected_state = np.concatenate([corrected_r_km * 1000, corrected_v_kms * 1000])
        corrected_residual = corrected_state - reference_state
        if pos_threshold < float('inf') or vel_threshold < float('inf'):
            delta_pos = corrected_residual[:3] - original_residual[:3]
            delta_v = corrected_residual[3:6] - original_residual[3:6]
            pos_correction_magnitude = np.linalg.norm(delta_pos)
            vel_correction_magnitude = np.linalg.norm(delta_v)
            original_pos_error = np.linalg.norm(original_residual[:3])
            original_vel_error = np.linalg.norm(original_residual[3:6])
            pos_ratio = pos_correction_magnitude / max(original_pos_error, 1e-6)
            vel_ratio = vel_correction_magnitude / max(original_vel_error, 1e-6)
            if pos_ratio > pos_threshold or vel_ratio > vel_threshold:
                return None
        return corrected_residual
    except Exception:
        return None


# compute simplified element changes due to delta-v in RIC frame
def _compute_simplified_element_changes_worker(elements, delta_v_rac_kms, orbital_state_m):
    a, e, i_deg, Omega_deg, omega_deg, nu_deg = elements
    i = np.radians(i_deg)
    omega = np.radians(omega_deg)
    nu = np.radians(nu_deg)
    mu = 3.986004418e14
    a_m = a * 1000
    r = np.linalg.norm(orbital_state_m[:3])
    v = np.linalg.norm(orbital_state_m[3:6])
    h = np.sqrt(mu * a_m * (1 - e ** 2))
    delta_vr = delta_v_rac_kms[0] * 1000
    delta_va = delta_v_rac_kms[1] * 1000
    delta_vc = delta_v_rac_kms[2] * 1000
    try:
        delta_a = ((2 * a_m ** 2 * v / mu) * delta_va +
                   (2 * a_m ** 2 * e * np.sin(nu) / mu) * delta_vr) / 1000
        delta_e = ((e + np.cos(nu)) / v) * delta_va + (np.sin(nu) / v) * delta_vr
        delta_i = np.degrees((r * np.cos(omega + nu) / h) * delta_vc)
        if abs(np.sin(i)) > 1e-6:
            delta_Omega = np.degrees((r * np.sin(omega + nu) / (h * np.sin(i))) * delta_vc)
        else:
            delta_Omega = 0.0
        delta_omega = 0.0
        delta_nu = 0.0
        delta_a = np.clip(delta_a, -10.0, 10.0)
        delta_e = np.clip(delta_e, -0.01, 0.01)
        delta_i = np.clip(delta_i, -1.0, 1.0)
        delta_Omega = np.clip(delta_Omega, -10.0, 10.0)
        delta_elements = np.array([delta_a, delta_e, delta_i, delta_Omega, delta_omega, delta_nu])
        if np.any(np.isnan(delta_elements)) or np.any(np.isinf(delta_elements)):
            return np.zeros(6)
        return delta_elements
    except Exception:
        return np.zeros(6)


# maneuver correction layer that always keeps correction results
class ManeuverCorrectionLayer(nn.Module):
    def __init__(self, data_config, enable_correction=True, pos_threshold=0.7, vel_threshold=1.0):
        super().__init__()
        self.enable_correction = enable_correction
        self.pos_threshold = pos_threshold
        self.vel_threshold = vel_threshold
        if self.enable_correction and data_config:
            self.scaler = data_config.get('unified_scaler', None)
            if self.scaler is None:
                raise ValueError("A unified scaler is required for maneuver correction.")
            validation_month = data_config.get('validation_month', 12)
            self.data_manager = ManeuverDataManager(
                res_data_file=data_config.get('res_data_file'),
                man_data_file=data_config.get('man_data_file'),
                max_time_diff_hours=data_config.get('max_time_diff_hours', 24),
                validation_month=validation_month
            )
            self.orbit_calculator = OrbitCalculator()
            self.max_workers = min(4, mp.cpu_count())
        else:
            self.data_manager = None
            self.scaler = None

    # forward pass that applies correction unconditionally where maneuvers occur
    def forward(self, predictions, metadata=None, reference_predictions=None):
        if self.training or not self.enable_correction or self.data_manager is None:
            return predictions
        if metadata is None:
            return predictions
        if reference_predictions is None:
            reference_predictions = predictions
        return self._apply_dual_path_corrections(predictions, metadata, reference_predictions)

    # apply per-timestep corrections in parallel without improvement gating
    def _apply_dual_path_corrections(self, modified_predictions, metadata, reference_predictions):
        device = modified_predictions.device
        batch_size, seq_len, channels = modified_predictions.shape
        start_time = metadata.get('start_time')
        time_step = metadata.get('time_step', 10)
        if start_time is None:
            return modified_predictions
        if hasattr(start_time, 'tzinfo') and start_time.tzinfo is None:
            start_time = start_time.replace(tzinfo=pd.Timestamp.utcnow().tz)
        if reference_predictions.shape != modified_predictions.shape:
            return modified_predictions
        corrected_predictions = modified_predictions.clone()
        for batch_idx in range(batch_size):
            correction_tasks = []
            correction_indices = []
            for seq_idx in range(seq_len):
                current_time = start_time + timedelta(seconds=seq_idx * time_step)
                maneuver_info = self.data_manager.check_maneuver_at_time(current_time)
                if maneuver_info['is_maneuver']:
                    task_args = (
                        modified_predictions[batch_idx, seq_idx].cpu(),
                        reference_predictions[batch_idx, seq_idx].cpu(),
                        current_time,
                        maneuver_info,
                        self.scaler,
                        self.orbit_calculator,
                        self.data_manager
                    )
                    correction_tasks.append(task_args)
                    correction_indices.append(seq_idx)
            if correction_tasks:
                if len(correction_tasks) > 1:
                    with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                        correction_results = list(executor.map(_dual_path_correction_worker, correction_tasks))
                else:
                    correction_results = [_dual_path_correction_worker(correction_tasks[0])]
                for idx, (result, info) in zip(correction_indices, correction_results):
                    if result is not None:
                        corrected_predictions[batch_idx, idx] = result.to(device)
        return corrected_predictions

    # compatibility wrapper for legacy API
    def _apply_maneuver_corrections_parallel(self, predictions, metadata):
        return self._apply_dual_path_corrections(predictions, metadata, predictions)
