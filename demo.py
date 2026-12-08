"""Run: python demo.py --backend analytic
Optional: python demo.py --backend mujoco
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from armbench.reference import analytical_elbow
from armbench.mujoco_reference import physics_elbow
from armbench.imu import simulate_imu
from armbench.process import process_trace, evaluate


def write_outputs(outdir, tr, raw, proc, metrics, save_plot=True):
    outdir.mkdir(parents=True, exist_ok=True)
    metrics_path = outdir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = outdir / "samples.csv"
    columns = {"time_s": tr.time_s, "theta_true_deg": np.rad2deg(tr.theta_rad),
               "theta_estimated_deg": np.rad2deg(proc.theta_estimated_rad)}
    for label, arr in [
        ("acc_true", tr.accel_true_mps2),
        ("acc_raw", raw["accel_raw_mps2"]),
        ("acc_cal", proc.accel_calibrated),
        ("acc_filtered", proc.accel_filtered),
        ("gyro_true", tr.gyro_true_rads),
        ("gyro_raw", raw["gyro_raw_rads"]),
        ("gyro_cal", proc.gyro_calibrated),
        ("gyro_filtered", proc.gyro_filtered),
    ]:
        for j, ax in enumerate("xyz"):
            columns[f"{label}_{ax}"] = arr[:, j]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))
    if save_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
        axs[0].plot(tr.time_s, np.rad2deg(tr.theta_rad), label="True elbow angle", linewidth=2)
        axs[0].plot(tr.time_s, np.rad2deg(proc.theta_estimated_rad), label="IMU estimated angle", alpha=.85)
        axs[0].set_ylabel("Angle (deg)")
        axs[1].plot(tr.time_s, np.rad2deg(tr.gyro_true_rads[:, 1]), label="True gyroscope Y")
        axs[1].plot(tr.time_s, np.rad2deg(raw["gyro_raw_rads"][:, 1]), label="Raw gyro Y", alpha=.45)
        axs[1].plot(tr.time_s, np.rad2deg(proc.gyro_filtered[:, 1]), label="Calibrated + LPF", alpha=.9)
        axs[1].set_ylabel("Angular velocity (deg/s)")
        axs[2].plot(tr.time_s, tr.accel_true_mps2[:, 0], label="True accel X")
        axs[2].plot(tr.time_s, raw["accel_raw_mps2"][:, 0], label="Raw accel X", alpha=.45)
        axs[2].plot(tr.time_s, proc.accel_filtered[:, 0], label="Calibrated + LPF", alpha=.9)
        axs[2].set_ylabel("Specific force X (m/s²)")
        axs[2].set_xlabel("Time (s)")
        for ax in axs:
            ax.legend(loc="best")
            ax.grid(alpha=.22)
            ax.axvspan(0, 2, color="gray", alpha=.08)
        fig.suptitle("Arm IMU benchmark (gray region: known stationary calibration)")
        fig.savefig(outdir / "plots.png", dpi=140)
        plt.close(fig)
    return metrics_path, csv_path


def main():
    parser = argparse.ArgumentParser(description="Upper-limb virtual MPU-6050 demonstration")
    parser.add_argument("--backend", choices=("analytic", "mujoco"), default="analytic")
    parser.add_argument("--duration", type=float, default=9.0)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    tr = (analytical_elbow(duration_s=args.duration) if args.backend == "analytic"
          else physics_elbow(duration_s=args.duration))
    raw = simulate_imu(tr.accel_true_mps2, tr.gyro_true_rads)
    proc = process_trace(tr.time_s, raw["accel_raw_mps2"], raw["gyro_raw_rads"])
    metrics = evaluate(tr, raw, proc)
    metrics["backend"] = args.backend
    metrics["calibration"] = "single known stationary orientation, 2s; offsets only"
    metric_file, csv_file = write_outputs(args.out, tr, raw, proc, metrics, not args.no_plot)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nSaved: {metric_file}, {csv_file}")
    if not args.no_plot:
        print(f"Saved: {args.out / 'plots.png'}")


if __name__ == "__main__":
    main()
