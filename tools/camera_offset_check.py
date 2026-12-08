"""Estimate one additive camera angle offset on the first 20 s; test later native frames.
Requires Stage 12.3 phone_camera_trial.py output (analyze --no-sim).
Not independent-session validation; phone reference is approximate.
"""
import argparse,json
from pathlib import Path
import numpy as np
from phone_camera_trial import interp,metrics

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trial',type=Path,default=Path('results/stage12/trial2'));p.add_argument('--out',type=Path,default=Path('results/camera_offset'));a=p.parse_args()
    c=np.genfromtxt(a.trial/'camera.csv',delimiter=',',names=True);d=np.genfromtxt(a.trial/'reanalysis/comparison.csv',delimiter=',',names=True)
    t=c['time_s'];x=c['angle_2d'];r=interp(d['time_s'],d['phone_angle'],t,.08);valid=(c['visibility']>=.7)&(c['upper_arm_tilt']<=15)&np.isfinite(x)&np.isfinite(r);tr=valid&(t<20);te=valid&(t>=20)
    if tr.sum()<30 or te.sum()<30:raise ValueError('Insufficient native camera observations')
    offset=float(np.mean((r-x)[tr]));y=np.clip(x+offset,0,180)
    report={'scope':__doc__,'offset_deg':offset,'fit_rows':int(tr.sum()),'test_rows':int(te.sum()),'fit_interval_s':[0,20],'before':metrics(x,r,te,True),'after':metrics(y,r,te,True)}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False));np.savez_compressed(a.out/'angles.npz',t=t,raw=x,corrected=y,reference=r,train=tr,test=te);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
