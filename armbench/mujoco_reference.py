"""Independent physical dynamics backend driven by joint-position servos.

Requires the optional 'mujoco' Python package. Shoulder + elbow are joints,
not a pre-rendered animation. MuJoCo computes site specific force and gyro.
"""
from pathlib import Path
import numpy as np
from .reference import Trace


def physics_elbow(duration_s=9.0, sample_rate_hz=100, rest_s=2.0,
                  amplitude_rad=0.85, frequency_hz=0.45):
    try:
        import mujoco
    except ImportError as e:
        raise RuntimeError("MuJoCo not installed. Run: pip install -r requirements-mujoco.txt") from e
    path = Path(__file__).resolve().parents[1] / "models" / "arm_2d.xml"
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    sim_dt = float(model.opt.timestep)
    stride = 1 / (sim_dt * sample_rate_hz)
    if abs(stride - round(stride)) > 1e-8:
        raise ValueError("Sample rate must divide MuJoCo step rate")
    steps_between_samples = int(round(stride))
    n_samples = int(round(duration_s * sample_rate_hz))
    records_t, records_q, records_a, records_w = [], [], [], []
    for _ in range(n_samples):
        for __ in range(steps_between_samples):
            tau = max(0.0, float(data.time) - rest_s)
            target = 0.5 * amplitude_rad * (1 - np.cos(2 * np.pi * frequency_hz * tau))
            data.ctrl[:] = [0.0, target]
            mujoco.mj_step(model, data)
        # mj_step integrates the state after sensor evaluation. Refresh the
        # sensors at the *current* qpos/qvel so reference and sensor match.
        mujoco.mj_forward(model, data)
        records_t.append(float(data.time))
        records_q.append(float(data.qpos[0] + data.qpos[1]))
        records_a.append(data.sensor("imu_accel").data.copy())
        records_w.append(data.sensor("imu_gyro").data.copy())
    time_s = np.array(records_t)
    # Normalize starting time: t=0 means first 100-Hz sample, so rest is ~2 sec.
    time_s = time_s - time_s[0]
    return Trace(time_s, np.array(records_q), np.array(records_a), np.array(records_w))
