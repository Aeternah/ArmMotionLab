#!/usr/bin/env python3
"""Measured boxing waveforms versus simulated sensor electronics, not motion prediction."""
import argparse, json
from dataclasses import replace
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from calibration_challenge import fit, measure, ImuConfig, G
from boxing_reference import FILES, load, acquire
ROOT=Path(__file__).resolve().parents[1]

def make(data, out):
    out.mkdir(parents=True, exist_ok=True)
    cfg=ImuConfig(accel_range_g=16,gyro_range_dps=2000,accel_lsb_per_g=2048,gyro_lsb_per_dps=16.4,
        accel_bias_mps2=np.array([1.,-.5,.8]),accel_scale=np.array([1.04,.97,1.02]),gyro_bias_rads=np.array([.12,-.08,.05]))
    b,k,bg=fit(cfg,22)
    result={'scope':'Measured IMU replay with additional artificial sensor errors. Independent six-position calibration of virtual electronics only. Not video/MuJoCo validation. No individual punch segmentation. Horizontal axis is sample index, not continuous elapsed time across recording boundaries.', 'doi':'10.5281/zenodo.14965635','nominal_hz':200,'injected':{'accel_bias_mps2':cfg.accel_bias_mps2.tolist(),'accel_scale':cfg.accel_scale.tolist(),'gyro_bias_rad_s':cfg.gyro_bias_rads.tolist()},'files':{}}
    for i,(name,md5) in enumerate(FILES.items()):
        p=data/name;acquire(p,md5,False);g,a,layout=load(p);a=a*G;w=np.deg2rad(g)
        ar,wr,rail=measure(a,w,replace(cfg,seed=100+i));ac=(ar-b)*k;wc=wr-bg
        def rmse(x,y): return float(np.sqrt(np.mean(np.sum((x-y)**2,axis=1))))
        r={'rows':len(a),'layout':layout,'rail_occupancy_percent':float(100*rail.mean())}
        for key,ref,raw,cal in [('accel_mps2',a,ar,ac),('gyro_rad_s',w,wr,wc)]:
            before,after=rmse(raw,ref),rmse(cal,ref);r[key]={'raw_vector_rmse':before,'calibrated_vector_rmse':after,'error_reduction_percent':100*(1-after/before) if before else None}
        # Window chosen for display only. All metrics above cover the entire file.
        peak=int(np.argmax(np.linalg.norm(a,axis=1)));lo=max(0,min(peak-100,len(a)-240));hi=min(len(a),lo+240);idx=np.arange(lo,hi);r['display_sample_range']=[lo,hi]
        fig,axes=plt.subplots(3,2,figsize=(12,7),sharex=True)
        for j in range(3):
            for col,(ref,raw,cal,unit) in enumerate([(a,ar,ac,'m/s²'),(w,wr,wc,'rad/s')]):
                ax=axes[j,col]; ax.plot(idx,raw[lo:hi,j],label='Virtual raw',alpha=.7,linewidth=1);ax.plot(idx,cal[lo:hi,j],label='Recalibrated',linewidth=1.2);ax.plot(idx,ref[lo:hi,j],label='Measured reference',linestyle='--',linewidth=1);ax.set_ylabel(f'{"XYZ"[j]} ({unit})');ax.grid(alpha=.2)
        axes[0,0].set_title('Accelerometer');axes[0,1].set_title('Gyroscope');axes[0,1].legend(fontsize=8);axes[2,0].set_xlabel('Sample index');axes[2,1].set_xlabel('Sample index');fig.suptitle(f'{p.stem} | measured replay, not motion prediction');fig.tight_layout();fig.savefig(out/f'{p.stem}.png',dpi=125);plt.close(fig)
        result['files'][name]=r;print(f'{name}: accel {r["accel_mps2"]["raw_vector_rmse"]:.4f} -> {r["accel_mps2"]["calibrated_vector_rmse"]:.4f} m/s²; gyro {r["gyro_rad_s"]["raw_vector_rmse"]:.4f} -> {r["gyro_rad_s"]["calibrated_vector_rmse"]:.4f} rad/s',flush=True)
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8');print('Saved:',out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=ROOT/'datasets/boxing/elite_imu');p.add_argument('--out',type=Path,default=ROOT/'results/professional_reference');a=p.parse_args();make(a.data,a.out)
if __name__=='__main__':main()
