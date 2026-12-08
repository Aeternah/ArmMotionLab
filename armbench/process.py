"""Stationary calibration, causal low-pass filter, and 1-DOF orientation fusion."""
from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, sosfilt
from .reference import G


@dataclass
class Processed:
    accel_calibrated: np.ndarray
    gyro_calibrated: np.ndarray
    accel_filtered: np.ndarray
    gyro_filtered: np.ndarray
    theta_estimated_rad: np.ndarray
    accel_bias_estimate: np.ndarray
    gyro_bias_estimate: np.ndarray


def rmse(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def process_trace(time_s, accel_raw_mps2, gyro_raw_rads,
                  rest_s=2.0, cutoff_hz=8.0, complementary_alpha=0.985):
    time_s = np.asarray(time_s)
    accel_raw_mps2 = np.asarray(accel_raw_mps2)
    gyro_raw_rads = np.asarray(gyro_raw_rads)
    if len(time_s) < 10 or np.any(np.diff(time_s) <= 0):
        raise ValueError("Time must be strictly increasing and contain >= 10 points")
    mask = (time_s >= 0.1) & (time_s < rest_s - 0.1)
    if mask.sum() < 5:
        raise ValueError("Need a known stationary calibration interval")
    dt = float(np.median(np.diff(time_s)))
    fs = 1.0 / dt
    if not (0 < cutoff_hz < fs / 2):
        raise ValueError("Low-pass cutoff must be below Nyquist")
    # Precondition: known static 'home' pose: R=I, so accelerometer=[0,0,+g].
    # This one-pose method determines offset but CANNOT estimate all scale errors.
    acc_bias = accel_raw_mps2[mask].mean(axis=0) - np.array([0, 0, G])
    gyr_bias = gyro_raw_rads[mask].mean(axis=0)
    acc_cal = accel_raw_mps2 - acc_bias
    gyr_cal = gyro_raw_rads - gyr_bias
    sos = butter(2, cutoff_hz, fs=fs, btype="lowpass", output="sos")
    # Causal forward-only processing; no future samples used.
    acc_fil = sosfilt(sos, acc_cal, axis=0)
    gyr_fil = sosfilt(sos, gyr_cal, axis=0)

    theta = np.zeros(len(time_s), dtype=float)
    for i in range(1, len(time_s)):
        if time_s[i] < rest_s:
            continue
        delta_t = time_s[i] - time_s[i - 1]
        # Valid for sagittal-plane elbow motion, with static shoulder angle=0.
        acc_angle = np.arctan2(-acc_fil[i, 0], acc_fil[i, 2])
        theta_gyro = theta[i - 1] + gyr_fil[i, 1] * delta_t
        theta[i] = (complementary_alpha * theta_gyro
                    + (1 - complementary_alpha) * acc_angle)
    return Processed(acc_cal, gyr_cal, acc_fil, gyr_fil, theta, acc_bias, gyr_bias)


def evaluate(trace, simulated, proc, rest_s=2.0):
    # Exclude calibration data and early filter transient from all result metrics.
    m = trace.time_s >= (rest_s + 0.35)
    stationary = (trace.time_s >= 0.6) & (trace.time_s < rest_s - 0.2)
    return {
        "n_evaluated": int(m.sum()),
        "stationary_accel_noise_raw_std_mps2": float(np.mean(np.std(
            simulated["accel_raw_mps2"][stationary], axis=0))),
        "stationary_accel_noise_filtered_std_mps2": float(np.mean(np.std(
            proc.accel_filtered[stationary], axis=0))),
        "stationary_gyro_noise_raw_std_dps": float(np.rad2deg(np.mean(np.std(
            simulated["gyro_raw_rads"][stationary], axis=0)))),
        "stationary_gyro_noise_filtered_std_dps": float(np.rad2deg(np.mean(np.std(
            proc.gyro_filtered[stationary], axis=0)))),
        "accel_rmse_raw_mps2": rmse(simulated["accel_raw_mps2"][m], trace.accel_true_mps2[m]),
        "accel_rmse_calibrated_mps2": rmse(proc.accel_calibrated[m], trace.accel_true_mps2[m]),
        "accel_rmse_filtered_mps2": rmse(proc.accel_filtered[m], trace.accel_true_mps2[m]),
        "gyro_rmse_raw_dps": np.rad2deg(rmse(simulated["gyro_raw_rads"][m], trace.gyro_true_rads[m])),
        "gyro_rmse_calibrated_dps": np.rad2deg(rmse(proc.gyro_calibrated[m], trace.gyro_true_rads[m])),
        "gyro_rmse_filtered_dps": np.rad2deg(rmse(proc.gyro_filtered[m], trace.gyro_true_rads[m])),
        "angle_rmse_deg": np.rad2deg(rmse(proc.theta_estimated_rad[m], trace.theta_rad[m])),
        "angle_mae_deg": float(np.rad2deg(np.mean(np.abs(proc.theta_estimated_rad[m] - trace.theta_rad[m])))),
        "angle_within_5deg_percent": float(100 * np.mean(np.rad2deg(
            np.abs(proc.theta_estimated_rad[m] - trace.theta_rad[m])) <= 5.0)),
        "scope": "internal synthetic reference; NOT independent experimental validation",
    }
