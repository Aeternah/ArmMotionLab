#!/usr/bin/env python3
"""Audit the actual recorded live/demo IMU chain, not camera accuracy."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def audit(folder):
    report = json.loads((folder / 'metrics.json').read_text())
    rows = np.atleast_1d(np.genfromtxt(folder / 'simulation.csv', delimiter=',', names=True))
    if len(rows) < 2:
        raise ValueError('Недостаточно отсчётов. Запусти движение и корректно останови.')
    mask = (rows['eligible'] == 1)
    if not mask.any():
        raise ValueError('Нет отсчётов с действительной командой')
    def vec(name):
        return np.column_stack([rows[f'{name}_{c}'] for c in 'xyz'])
    def rmse(x, y):
        return float(np.sqrt(np.mean(np.sum((x[mask] - y[mask])**2, axis=1))))
    result = {'session': folder.name, 'demo': report['demo'], 'profile_used': report.get('imu_profile_used', False), 'eligible_samples': int(mask.sum()), 'total_samples': len(rows), 'accel_range_g': report['accel_range_g'], 'gyro_range_dps': report['gyro_range_dps'], 'servo_within_5deg_percent': float(100*np.mean(np.abs(rows['command_deg'][mask]-rows['joint_deg'][mask]) <= 5)), 'signals': {}}
    for sensor,unit in [('accel','m/s^2'), ('gyro','rad/s')]:
        ideal, raw, corrected, filtered = (vec(f'{p}_{sensor}') for p in ['ideal','raw','cal','filtered'])
        if sensor == 'accel':
            calculated = (raw - np.asarray(report['accel_bias'])) * np.asarray(report['accel_gain'])
        else:
            calculated = raw - np.asarray(report['gyro_bias'])
        before, after, final = [rmse(x,ideal) for x in (raw,corrected,filtered)]
        result['signals'][sensor] = {'unit':unit,'raw_rmse':before,'corrected_rmse':after,'filtered_rmse':final,'reduction_percent':100*(1-after/before) if before else None,'correction_max_abs_difference':float(np.max(np.abs(calculated-corrected))), 'saturated_percent':float(100*np.mean(rows[f'{sensor}_saturated'][mask]))}
    result['sample_period_median_s'] = float(np.median(np.diff(rows['sim_time_s'])))
    result['profile_snapshot_exists'] = (folder/'imu_profile.json').exists()
    if result['profile_used'] and result['profile_snapshot_exists']:
        snapshot=json.loads((folder/'imu_profile.json').read_text())
        result['profile_coefficients_match']=bool(np.allclose(snapshot['coefficients'],[report['accel_bias'],report['accel_gain'],report['gyro_bias']],rtol=0,atol=1e-10))
        result['profile_ranges_match']=snapshot['settings']['ag']==report['accel_range_g'] and snapshot['settings']['gr']==report['gyro_range_dps']
    result['scope'] = 'Comparison to ideal virtual MuJoCo IMU on same simulation samples. Not independent human-motion or camera accuracy. Filtering RMSE includes delay.'
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path)
    args=parser.parse_args()
    folder=args.session
    if folder is None:
        folders=sorted(p.parent for p in (ROOT/'results/live3d').glob('*/metrics.json') if (p.parent/'simulation.csv').exists())
        if not folders: raise SystemExit('Нет сохранённых сессий live3d.')
        folder=folders[-1]
    result=audit(folder)
    (folder/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2,allow_nan=False))
    if any(v['correction_max_abs_difference']>1e-8 for v in result['signals'].values()): raise SystemExit('FAIL: correction differs from saved coefficients')
    if result['profile_used'] and not result['profile_snapshot_exists']: raise SystemExit('FAIL: profile snapshot missing')
    if result.get('profile_coefficients_match') is False or result.get('profile_ranges_match') is False: raise SystemExit('FAIL: profile does not match session metadata')
    print('PASS: saved corrections match recorded coefficients. See audit.json.')

if __name__=='__main__': main()
