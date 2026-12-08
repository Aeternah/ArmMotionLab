"""Six-position diagonal accelerometer calibration; stationary gyro bias.
Input: independent cal/test sets, or disjoint time windows of the same six ZIP exports (--split).
"""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

G = 9.80665
POSES = ('px', 'nx', 'py', 'ny', 'pz', 'nz')
TARGET = np.repeat(np.eye(3), 2, axis=0) * np.tile([1, -1], 3)[:, None] * G


def load_stream(z, name):
    matches = [p for p in z.namelist() if Path(p).name.lower() == f'{name}.csv'.lower()]
    if len(matches) != 1:
        raise ValueError(f'{name}.csv missing or ambiguous; ZIP contains {z.namelist()}')
    rows = list(csv.reader(io.StringIO(z.read(matches[0]).decode('utf-8-sig'))))
    expected = ['time_s', *('ax ay az' if name == 'Accelerometer' else 'wx wy wz').split()]
    if not rows or [v.strip().lower() for v in rows[0]] != expected:
        raise ValueError(f'{name}: expected {expected}, got {rows[0] if rows else None}')
    a = np.array([[float(v) for v in row] for row in rows[1:] if row], dtype=float)
    if a.ndim != 2 or a.shape[1] != 4 or len(a) < 20 or not np.isfinite(a).all():
        raise ValueError('Invalid or insufficient sensor readings')
    dt = np.diff(a[:,0])
    if np.any(dt <= 0):
        raise ValueError(f'{name}: timestamps must be strictly increasing')
    return a, float(1/np.median(dt))


def select(a, lo, hi):
    v = a[(a[:,0] >= lo) & (a[:,0] < hi), 1:]
    if len(v) < 20:
        raise ValueError(f'Insufficient samples in [{lo}, {hi})')
    return v


def quality(a, w, i, label):
    am = a.mean(0)
    if np.dot(am, TARGET[i]) / G < 0.85 * G or np.linalg.norm(am - TARGET[i]) > 3:
        raise ValueError(f'{label}: wrong axis/sign or large orientation error; mean={am}')
    warnings = []
    if np.max(a.std(0)) > 0.2 or np.max(w.std(0)) > 0.04:
        warnings.append('High variability: possible motion or sensor noise; inspect before trusting results.')
    return dict(accel_samples=len(a), gyro_samples=len(w), accel_mean_mps2=am.tolist(),
                accel_std_mps2=a.std(0).tolist(), gyro_mean_rad_s=w.mean(0).tolist(),
                gyro_std_rad_s=w.std(0).tolist(), warnings=warnings)


def read_sets(folder, trim, split=False, gap=4.):
    cal_a, cal_w, test_a, test_w, cal_rates, test_rates = [], [], [], [], [], []
    details = {}
    for i, pose in enumerate(POSES):
        def read(path):
            with ZipFile(path) as z:
                a, fa = load_stream(z, 'Accelerometer')
                w, fw = load_stream(z, 'Gyroscope')
            return a, w, [fa, fw]
        a, w, rates = read(folder/'cal'/f'{pose}.zip')
        start = max(a[0,0], w[0,0]); end = min(a[-1,0], w[-1,0])
        lo, hi = start+trim, end-trim
        if split:
            mid = (lo+hi)/2
            cwin, twin = (lo, mid-gap/2), (mid+gap/2, hi)
            if cwin[1]-cwin[0] < 5:
                raise ValueError(f'{pose}: need at least {2*trim+gap+10:g}s common recording; got {end-start:.2f}s. Use smaller --trim/--gap if appropriate.')
            ta, tw, trates = a, w, rates
        else:
            cwin = (lo, hi)
            ta, tw, trates = read(folder/'test'/f'{pose}.zip')
            twin = (max(ta[0,0],tw[0,0])+trim, min(ta[-1,0],tw[-1,0])-trim)
        ca, cw = select(a,*cwin), select(w,*cwin)
        va, vw = select(ta,*twin), select(tw,*twin)
        details[pose] = dict(common_duration_s=float(end-start), calibration_window_s=list(cwin), test_window_s=list(twin),
                             calibration=quality(ca,cw,i,f'{pose}/cal'), test=quality(va,vw,i,f'{pose}/test'))
        cal_a.append(ca); cal_w.append(cw); test_a.append(va); test_w.append(vw)
        cal_rates.append(rates); test_rates.append(trates)
    return cal_a, cal_w, cal_rates, test_a, test_w, test_rates, details


def fit(acc, gyro):
    means = np.array([a.mean(0) for a in acc])
    plus = means[[0, 2, 4], np.arange(3)]
    minus = means[[1, 3, 5], np.arange(3)]
    bias = (plus + minus) / 2
    gain = 2 * G / (plus - minus)
    gyro_bias = np.array([w.mean(0) for w in gyro]).mean(0)
    return bias, gain, gyro_bias


def metrics(acc, gyro, bias, gain, gyro_bias):
    before = np.concatenate([a - ref for a, ref in zip(acc, TARGET)])
    after = np.concatenate([(a - bias) * gain - ref for a, ref in zip(acc, TARGET)])
    w = np.concatenate(gyro)
    rms = lambda x: float(np.sqrt(np.mean(np.sum(x*x, axis=1))))
    return dict(accel_vector_rmse_before_mps2=rms(before), accel_vector_rmse_after_mps2=rms(after),
                gyro_vector_rmse_before_rad_s=rms(w), gyro_vector_rmse_after_rad_s=rms(w-gyro_bias),
                per_pose_mean_error_before_mps2=[float(np.linalg.norm(a.mean(0)-ref)) for a,ref in zip(acc,TARGET)],
                per_pose_mean_error_after_mps2=[float(np.linalg.norm((a.mean(0)-bias)*gain-ref)) for a,ref in zip(acc,TARGET)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('datasets/phone'))
    p.add_argument('--out', type=Path, default=Path('results/phone_calibration'))
    p.add_argument('--trim', type=float, default=3.)
    p.add_argument('--split', action='store_true', help='Use separate time windows of each cal ZIP')
    p.add_argument('--gap', type=float, default=4., help='Gap between calibration and held-out windows in seconds')
    args = p.parse_args()
    if args.trim < 0 or args.gap < 0: p.error('trim and gap must be nonnegative')
    cal_a, cal_w, cal_rates, test_a, test_w, test_rates, details = read_sets(args.data, args.trim, args.split, args.gap)
    bias, gain, wb = fit(cal_a, cal_w)
    report = dict(validation_mode='held_out_same_recording' if args.split else 'separate_recordings',
                  limitation='Same placements and recording sessions; not independent repeatability.' if args.split else 'Separate recordings; nominal gravity and approximate placement.',
                  pose_details=details, scope='Static six-position check; not dynamic angle accuracy or a traceable instrument calibration.',
                  nominal_g_mps2=G, pose_order=POSES, accel_bias_mps2=bias.tolist(), accel_gain=gain.tolist(), gyro_bias_rad_s=wb.tolist(),
                  calibration_rates_hz=cal_rates, test_rates_hz=test_rates,
                  calibration=metrics(cal_a, cal_w,bias,gain,wb), test=metrics(test_a,test_w,bias,gain,wb))
    args.out.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,1,figsize=(9,7),layout='constrained')
    x=np.arange(6); m=report['test']
    for sensor,unit in [('accel','mps2'),('gyro','rad_s')]:
        before=m[f'{sensor}_vector_rmse_before_{unit}']; after=m[f'{sensor}_vector_rmse_after_{unit}']
        m[f'{sensor}_rmse_reduction_percent']=100*(1-after/before) if before else None
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    label='Held-out time windows' if args.split else 'Separate recordings'
    axes[0].bar(x-.18,m['per_pose_mean_error_before_mps2'],.36,label='Before')
    axes[0].bar(x+.18,m['per_pose_mean_error_after_mps2'],.36,label='After')
    axes[0].set(xticks=x,xticklabels=POSES,ylabel='Mean vector error (m/s²)',title=label+': static accelerometer'); axes[0].legend()
    axes[1].bar(['Before','After'],[m['gyro_vector_rmse_before_rad_s'],m['gyro_vector_rmse_after_rad_s']]); axes[1].set(ylabel='Vector RMSE (rad/s)',title=label+': stationary gyro')
    fig.savefig(args.out/'plots.png',dpi=150); plt.close(fig)
    print(json.dumps({k:v for k,v in report.items() if k != 'pose_details'},indent=2))
    for pose, info in details.items():
        for part in ('calibration','test'):
            for warning in info[part]['warnings']:
                print(f'WARNING {pose}/{part}: {warning}')
    print(f'Saved: {args.out}/metrics.json and plots.png')

if __name__ == '__main__': main()
