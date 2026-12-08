"""Analytically known ground truth for one moving elbow joint.

World coordinate system: X right, Y out of movement plane, Z up.
Shoulder & elbow stationary at the start; forearm rotates around +Y.
The IMU local axes coincide with world axes when elbow angle is zero.
Accelerometer returns *specific force*: R.T @ (world_accel - gravity).
"""
from dataclasses import dataclass
import numpy as np

G = 9.80665


@dataclass
class Trace:
    time_s: np.ndarray
    theta_rad: np.ndarray
    accel_true_mps2: np.ndarray
    gyro_true_rads: np.ndarray


def analytical_elbow(duration_s=9.0, sample_rate_hz=100, rest_s=2.0,
                     amplitude_rad=0.85, frequency_hz=0.45,
                     forearm_imu_radius_m=0.23) -> Trace:
    """Compute exact kinematics and specific force without numerical differentiation."""
    if duration_s <= rest_s or sample_rate_hz <= 0 or forearm_imu_radius_m <= 0:
        raise ValueError("Invalid trajectory parameters")
    n = round(duration_s * sample_rate_hz)
    t = np.arange(n, dtype=float) / sample_rate_hz
    tau = np.maximum(0.0, t - rest_s)
    active = (t >= rest_s).astype(float)
    w = 2 * np.pi * frequency_hz
    q = 0.5 * amplitude_rad * (1 - np.cos(w * tau)) * active
    qd = 0.5 * amplitude_rad * w * np.sin(w * tau) * active
    qdd = 0.5 * amplitude_rad * w * w * np.cos(w * tau) * active

    # p_world = [ -r*sin(q), 0, -upper_length - r*cos(q) ]
    # Second derivative gives the real translational acceleration of IMU.
    r = forearm_imu_radius_m
    ax_world = r * np.sin(q) * qd**2 - r * np.cos(q) * qdd
    az_world = r * np.cos(q) * qd**2 + r * np.sin(q) * qdd

    # R_y(q)^T @ [ax_world, 0, az_world + G]
    accel = np.column_stack((
        np.cos(q) * ax_world - np.sin(q) * (az_world + G),
        np.zeros_like(t),
        np.sin(q) * ax_world + np.cos(q) * (az_world + G),
    ))
    gyro = np.column_stack((np.zeros_like(t), qd, np.zeros_like(t)))
    return Trace(t, q, accel, gyro)
