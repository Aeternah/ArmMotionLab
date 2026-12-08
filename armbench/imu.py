"""Simplified MPU-6050-like measurement chain (16-bit samples).

Full scale values + LSB sensitivities match MPU-6050 data sheet FS_SEL/AFS_SEL=0.
Bias, scale, and sample noise below are *illustrative assumptions*, not actual
calibration values for a particular chip or a strict sensor noise specification.
"""
from dataclasses import dataclass, field
import numpy as np
from .reference import G


@dataclass
class ImuConfig:
    accel_bias_mps2: np.ndarray = field(default_factory=lambda: np.array([0.18, -0.12, 0.10]))
    gyro_bias_rads: np.ndarray = field(default_factory=lambda: np.array([0.012, -0.020, 0.014]))
    accel_scale: np.ndarray = field(default_factory=lambda: np.array([1.010, 0.991, 1.006]))
    gyro_scale: np.ndarray = field(default_factory=lambda: np.array([1.008, 0.996, 1.005]))
    accel_white_noise_std_mps2: float = 0.065
    gyro_white_noise_std_rads: float = 0.0015
    seed: int = 42
    accel_range_g: int = 2
    gyro_range_dps: int = 250
    accel_lsb_per_g: int = 16384
    gyro_lsb_per_dps: int = 131


def _sample_adc(signal, unit_per_count, full_scale):
    """Quantize with correct asymmetric signed 16-bit ADC word boundaries."""
    clipped = np.clip(signal, -full_scale, full_scale)
    counts = np.clip(np.rint(clipped / unit_per_count), -32768, 32767).astype(np.int16)
    return counts, counts.astype(np.float64) * unit_per_count


def simulate_imu(true_accel_mps2, true_gyro_rads, config=None):
    config = config or ImuConfig()
    rng = np.random.default_rng(config.seed)
    accel = np.asarray(true_accel_mps2)
    gyro = np.asarray(true_gyro_rads)
    if accel.shape != gyro.shape or accel.ndim != 2 or accel.shape[1] != 3:
        raise ValueError("Expected N x 3 acceleration and gyroscope arrays")
    acc_signal = (accel * config.accel_scale + config.accel_bias_mps2
                  + rng.normal(0, config.accel_white_noise_std_mps2, accel.shape))
    gyr_signal = (gyro * config.gyro_scale + config.gyro_bias_rads
                  + rng.normal(0, config.gyro_white_noise_std_rads, gyro.shape))
    # MPU ±2 g = 16384 LSB/g; ±250 deg/s = 131 LSB/(deg/s).
    acc_counts, acc_raw = _sample_adc(acc_signal, G / config.accel_lsb_per_g,
                                     config.accel_range_g * G)
    gyro_unit = np.pi / 180 / config.gyro_lsb_per_dps
    gyr_counts, gyr_raw = _sample_adc(gyr_signal, gyro_unit,
                                     np.deg2rad(config.gyro_range_dps))
    return {
        "accel_counts": acc_counts, "gyro_counts": gyr_counts,
        "accel_raw_mps2": acc_raw, "gyro_raw_rads": gyr_raw,
    }
