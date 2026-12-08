#!/usr/bin/env python3
"""Diagnose saved replays, no claim of independent accuracy."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter,sosfiltfilt


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,default=Path('results/replay/my_arm/samples.csv')); p.add_argument('--out',type=Path,default=Path('results/replay/diagnostics')); a=p.parse_args()
    d=pd.read_csv(a.input); t=d.source_time_s.to_numpy(); theta=d.source_flexion_deg.to_numpy(); dt=np.diff(t); fs=1/np.median(dt)
    if len(t)<50 or not np.isfinite(t).all() or np.any(dt<=0) or not np.allclose(dt,1/fs,atol=1e-5): raise ValueError('Expected uniform saved simulation time and >=50 samples')
    if not np.isfinite(theta).all(): raise ValueError('Invalid source angles')
    filt=sosfiltfilt(butter(2,2,fs=fs,output='sos'),theta)
    def rms(x): return float(np.sqrt(np.mean(np.asarray(x)**2)))
    def deriv(x): return np.gradient(x,t)
    rawacc=d[[f'raw_accel_mps2_{i}' for i in 'xyz']].to_numpy(); rawgyro=d[[f'raw_gyro_rad_s_{i}' for i in 'xyz']].to_numpy()
    # Detect rail codes, not exact clipping events (a quantized sample can naturally land there).
    def rail(arr,unit):
        n=np.rint(arr/unit); return float(100*np.mean(np.any((n<=-32768)|(n>=32767),axis=1)))
    report={'scope':'Offline zero-phase illustrative trajectory smoothing; not a new physics run or accuracy validation. Rail occupancy is not exact clipping event count.', 'rate_hz':float(fs),'angle_change_rmse_deg':rms(filt-theta),'angular_velocity_rms_before_deg_s':rms(deriv(theta)),'angular_velocity_rms_after_deg_s':rms(deriv(filt)),'angular_acceleration_rms_before_deg_s2':rms(deriv(deriv(theta))),'angular_acceleration_rms_after_deg_s2':rms(deriv(deriv(filt))),'accel_rail_occupancy_percent':rail(rawacc,9.80665/16384),'gyro_rail_occupancy_percent':rail(rawgyro,np.pi/180/131)}
    a.out.mkdir(parents=True,exist_ok=True); (a.out/'metrics.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(3,1,sharex=True,figsize=(11,8))
    for i,(before,after,label) in enumerate([(theta,filt,'Angle (deg)'),(deriv(theta),deriv(filt),'Velocity (deg/s)'),(deriv(deriv(theta)),deriv(deriv(filt)),'Acceleration (deg/s²)')]):
        ax[i].plot(t,before,label='Original'); ax[i].plot(t,after,label='Offline LPF 2 Hz'); ax[i].set_ylabel(label); ax[i].legend()
    ax[-1].set_xlabel('Source time (s)'); fig.tight_layout(); fig.savefig(a.out/'diagnostics.png',dpi=140); plt.close(fig)

if __name__=='__main__': main()
