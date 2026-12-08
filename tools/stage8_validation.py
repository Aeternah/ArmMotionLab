#!/usr/bin/env python3
"""Reproducible virtual calibration and controlled offline servo parameter sweep.
No external reference to actual human angle or physical IMU calibration.
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from armbench.imu import ImuConfig, simulate_imu
G = 9.80665
AXES = 'xyz'
BASELINE = (2., 60., 5.)  # command cutoff Hz, elbow kp, elbow kv from Stage 7
TRAIN = ROOT/'results/live/20261204_090427'
TEST = ROOT/'results/live/20261204_090620'


def rmse(e):
    return float(np.sqrt(np.mean(np.asarray(e)**2)))


def vector_rmse(e):
    return float(np.sqrt(np.mean(np.sum(np.asarray(e)**2, axis=1))))


def angle_metrics(error):
    return {'rmse_deg': rmse(error), 'mae_deg': float(np.mean(abs(error))),
            'within_5deg_percent': float(100*np.mean(abs(error)<=5))}


def report(out, obj):
    (out/'metrics.json').write_text(json.dumps(obj, indent=2, allow_nan=False))
    print(json.dumps(obj, indent=2, allow_nan=False)); print('Saved:', out)


def calibration_fit(raw, gyro):
    """raw shape (6,N,3); order +X,-X,+Y,-Y,+Z,-Z."""
    means = raw.mean(axis=1)
    plus = means[[0,2,4], np.arange(3)]
    minus = means[[1,3,5], np.arange(3)]
    if np.any(plus-minus < G): raise ValueError('Bad six-position input')
    return (plus+minus)/2, 2*G/(plus-minus), gyro.reshape(-1,3).mean(axis=0)


def measure(a, w, cfg):
    ans = simulate_imu(a,w,cfg)
    return ans['accel_raw_mps2'], ans['gyro_raw_rads'], ans['accel_counts'], ans['gyro_counts']


def rail(counts):
    return np.any((counts == -32768)|(counts == 32767),axis=1)


def evaluate(a,w,cfg,b,k,bg):
    ar,wr,ac,wc=measure(a,w,cfg)
    aa=(ar-b)*k; ww=wr-bg
    ra=rail(ac); rw=rail(wc)
    return {'accel_vector_rmse_before_mps2':vector_rmse(ar-a),
            'accel_vector_rmse_after_mps2':vector_rmse(aa-a),
            'gyro_vector_rmse_before_rad_s':vector_rmse(wr-w),
            'gyro_vector_rmse_after_rad_s':vector_rmse(ww-w),
            'accel_rail_occupancy_percent':float(100*ra.mean()),
            'gyro_rail_occupancy_percent':float(100*rw.mean()),
            'rows':len(a)}


def calibrate(args):
    df=pd.read_csv(args.test/'simulation.csv')
    mask=(df.eligible==1).to_numpy()
    a=df[[f'ideal_accel_{x}' for x in AXES]].to_numpy(float)[mask]
    w=df[[f'ideal_gyro_{x}' for x in AXES]].to_numpy(float)[mask]
    if len(a)<100 or not np.isfinite(a).all() or not np.isfinite(w).all():
        raise ValueError('Insufficient finite eligible simulation samples')
    cfg=ImuConfig(); n=1000
    poses=np.stack([s*G*np.eye(3)[i] for i in range(3) for s in (1,-1)])
    ideal=np.repeat(poses,n,axis=0); stationary=np.zeros_like(ideal)
    # Separate seed for the fit and each test. Same configured sensor, different noise.
    raw,gyro,_,_=measure(ideal,stationary,replace(cfg,seed=101))
    b,k,bg=calibration_fit(raw.reshape(6,n,3),gyro)
    rng=np.random.default_rng(202)
    directions=rng.normal(size=(12,3)); directions/=np.linalg.norm(directions,axis=1)[:,None]
    other=np.repeat(G*directions,n,axis=0)
    stat=evaluate(other,np.zeros_like(other),replace(cfg,seed=303),b,k,bg)
    dynamic={}
    for ag,gd,al,gl in [(2,250,16384,131),(4,500,8192,65.5)]:
        c=replace(cfg,seed=404,accel_range_g=ag,gyro_range_dps=gd,accel_lsb_per_g=al,gyro_lsb_per_dps=gl)
        # Refit per hardware range using the same pose protocol.
        rr,gg,_,_=measure(ideal,stationary,replace(c,seed=101))
        bb,kk,gb=calibration_fit(rr.reshape(6,n,3),gg)
        dynamic[f'{ag}g_{gd}dps']=evaluate(a,w,c,bb,kk,gb)
        dynamic[f'{ag}g_{gd}dps']['accel_lsb_mps2']=G/al
        dynamic[f'{ag}g_{gd}dps']['gyro_lsb_rad_s']=np.pi/180/gl
    obj={'scope':'Synthetic sensor model with illustrative fixed bias/scale and white noise. Calibration on six known ideal vectors; separate simulated static orientations and noise seeds for evaluation. Dynamic inputs are ideal MuJoCo outputs, not real phone data. Gyro only zero-offset calibration; gyro scale remains uncorrected. Rail occupancy is not exact clipping event count.',
         'dynamic_source':str(args.test/'simulation.csv'), 'fit_samples':len(ideal),
         'accel_bias_estimated_mps2':b.tolist(),'accel_bias_injected_mps2':cfg.accel_bias_mps2.tolist(),
         'accel_gain_estimated':k.tolist(),'accel_gain_expected':(1/cfg.accel_scale).tolist(),
         'gyro_bias_estimated_rad_s':bg.tolist(),'gyro_bias_injected_rad_s':cfg.gyro_bias_rads.tolist(),
         'static_test':stat,'dynamic_test':dynamic}
    out=args.out/'calibration'; out.mkdir(parents=True,exist_ok=True)
    groups={'static':stat, **dynamic}; fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,sensor,unit in [(axes[0],'accel','mps2'),(axes[1],'gyro','rad_s')]:
        x=np.arange(len(groups)); before=[v[f'{sensor}_vector_rmse_before_{unit}'] for v in groups.values()]; after=[v[f'{sensor}_vector_rmse_after_{unit}'] for v in groups.values()]
        ax.bar(x-.18,before,.36,label='Before'); ax.bar(x+.18,after,.36,label='After'); ax.set_xticks(x,list(groups),rotation=15); ax.set_ylabel('Vector RMSE ('+unit+')'); ax.legend(); ax.grid(axis='y',alpha=.25)
    fig.suptitle('Virtual six-position calibration | held-out simulated inputs'); fig.tight_layout(); fig.savefig(out/'calibration.png',dpi=140); plt.close(fig)
    report(out,obj)


def segments(path):
    df=pd.read_csv(path/'camera.csv')
    t=df.host_time_s.to_numpy(float); q=df.flexion_3d_deg.to_numpy(float)
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0): raise ValueError('Invalid camera timestamps')
    valid=(df.valid.to_numpy()==1)&(df.paused.to_numpy()==0)&np.isfinite(q)&(q>=0)&(q<=180)
    idx=np.flatnonzero(valid)
    if not len(idx): raise ValueError('No valid camera frames')
    chunks=np.split(idx,np.flatnonzero((np.diff(idx)>1)|(np.diff(t[idx])>.15))+1)
    # Do not fill missing frames. Each candidate gets identical segments and start state.
    selected=[(t[x]-t[x[0]],q[x]) for x in chunks if t[x[-1]]-t[x[0]]>=1.5]
    if not selected: raise ValueError('No contiguous valid segments >= 1.5 seconds')
    return selected,{'frames':len(t),'valid_unpaused_frames':int(valid.sum()),'segments':len(selected),
                     'retained_duration_s':float(sum(x[-1] for x,y in selected)), 'recording_duration_s':float(t[-1]-t[0])}


def servo_run(xml, segs, config):
    import mujoco
    hz,kp,kv=config
    tree=ET.parse(xml); actuator=tree.getroot().find("./actuator/position[@name='elbow_servo']")
    if actuator is None: raise ValueError('Missing elbow servo')
    actuator.set('kp',str(kp)); actuator.set('kv',str(kv))
    model=mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'))
    dt=float(model.opt.timestep); stride=round(.01/dt)
    if stride<1 or not np.isclose(stride*dt,.01): raise ValueError('Physics step must divide 0.01 s')
    eid=model.joint('elbow').id; eq=int(model.jnt_qposadr[eid]); si=model.actuator('shoulder_servo').id; ei=model.actuator('elbow_servo').id
    lo,hi=np.degrees(model.jnt_range[eid]); rows=[]
    alpha=1 if hz==0 else -np.expm1(-2*np.pi*hz*dt)
    for segment,(t,q) in enumerate(segs):
        d=mujoco.MjData(model); filt=float(np.clip(q[0],lo,hi)); d.qpos[eq]=np.radians(filt); d.ctrl[ei]=np.radians(filt); d.ctrl[si]=0; mujoco.mj_forward(model,d)
        n=int(np.floor(t[-1]/.01))*stride
        for i in range(n):
            stamp=i*dt; raw=float(q[min(len(q)-1,np.searchsorted(t,stamp,side='right')-1)])
            clipped=float(np.clip(raw,lo,hi)); filt+=alpha*(clipped-filt)
            d.ctrl[ei]=np.radians(filt); mujoco.mj_step(model,d)
            if (i+1)%stride or (i+1)*dt<.5: continue
            mujoco.mj_forward(model,d)
            acc=d.sensor('imu_accel').data.copy(); gyr=d.sensor('imu_gyro').data.copy()
            rows.append([segment,(i+1)*dt,raw,clipped,filt,np.degrees(d.qpos[eq]),*acc,*gyr])
    cols=['segment','time_s','raw_deg','clipped_deg','filtered_deg','joint_deg',*[f'a{x}' for x in AXES],*[f'w{x}' for x in AXES]]
    df=pd.DataFrame(rows,columns=cols)
    if not len(df) or not np.isfinite(df.to_numpy()).all(): raise ValueError('Simulation produced no finite samples')
    a=df[['ax','ay','az']].to_numpy(); w=df[['wx','wy','wz']].to_numpy(); cfg=ImuConfig()
    _,_,ac,wc=measure(a,w,cfg)
    met={'cutoff_hz':hz,'kp':kp,'kv':kv,'rows':len(df),
         'vs_raw_camera':angle_metrics((df.joint_deg-df.raw_deg).to_numpy()),
         'vs_filtered_command':angle_metrics((df.joint_deg-df.filtered_deg).to_numpy()),
         'filter_and_clip_change_rmse_deg':rmse(df.filtered_deg-df.raw_deg),
         'command_clipped_percent':float(100*np.mean(abs(df.raw_deg-df.clipped_deg)>1e-8)),
         'accel_rail_percent':float(100*rail(ac).mean()),'gyro_rail_percent':float(100*rail(wc).mean())}
    return met,df


def tune(args):
    if args.train.resolve()==args.test.resolve(): raise ValueError('Training and evaluation sessions must differ')
    train,train_info=segments(args.train); test,test_info=segments(args.test)
    candidates=[(hz,kp,kv) for hz in (0.,1.,2.,4.) for kp,kv in ((60.,5.),(100.,7.),(160.,9.))]
    results=[]
    for c in candidates:
        m,_=servo_run(args.xml,train,c); results.append(m); print('train',c,'RMSE raw',round(m['vs_raw_camera']['rmse_deg'],3),'rails',round(m['accel_rail_percent']+m['gyro_rail_percent'],3),flush=True)
    # Prefer low rail occupancy, then minimum error against the unchanged camera input.
    # If none satisfies the pre-set threshold, minimize summed rail occupancy first.
    feasible=[m for m in results if max(m['accel_rail_percent'],m['gyro_rail_percent'])<=1.]
    key=lambda m: m['vs_raw_camera']['rmse_deg']
    best=min(feasible,key=key) if feasible else min(results,key=lambda m:(m['accel_rail_percent']+m['gyro_rail_percent'],key(m)))
    picked=(best['cutoff_hz'],best['kp'],best['kv'])
    base,bdf=servo_run(args.xml,test,BASELINE); chosen,cdf=servo_run(args.xml,test,picked)
    out=args.out/'servo'; out.mkdir(parents=True,exist_ok=True); bdf.to_csv(out/'baseline.csv',index=False); cdf.to_csv(out/'selected.csv',index=False)
    fig,axs=plt.subplots(2,1,figsize=(11,7))
    # Plot longest test segment; metrics aggregate all retained segments.
    seg=bdf.groupby('segment').size().idxmax(); b=bdf[bdf.segment==seg]; c=cdf[cdf.segment==seg]
    axs[0].plot(b.time_s,b.raw_deg,label='Unchanged camera input'); axs[0].plot(b.time_s,b.joint_deg,label='Baseline'); axs[0].plot(c.time_s,c.joint_deg,label='Selected'); axs[0].set_ylabel('Angle (deg)'); axs[0].set_title('Longest retained evaluation segment'); axs[0].legend()
    names=['Raw camera RMSE','Filtered command RMSE']; x=np.arange(2)
    for j,(label,m) in enumerate([('Baseline',base),('Selected',chosen)]): axs[1].bar(x+(j-.5)*.35,[m['vs_raw_camera']['rmse_deg'],m['vs_filtered_command']['rmse_deg']],.35,label=label)
    axs[1].set_xticks(x,names); axs[1].set_ylabel('RMSE (deg)'); axs[1].legend(); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=140); plt.close(fig)
    report(out,{'scope':'Offline causal zero-order-hold servo replay of recorded 3D camera angles. Same input and mask for all candidates. Gaps and paused frames split segments; reset state and exclude first 0.5s of each retained segment. Not identical to live metrics or independent camera accuracy. Fixed shoulder command and original joint limits.',
        'train_path':str(args.train),'evaluation_path':str(args.test),'train_data':train_info,'evaluation_data':test_info,
        'selection_rule':'On first session only: lowest RMSE vs unchanged camera angle among candidates with <=1% rail occupancy for each sensor; otherwise lowest sum rail occupancy then RMSE. Second session previously observed in Stage 7, not a fully blind study.',
        'train_results':results,'selected_on_train':best,'evaluation_baseline':base,'evaluation_selected':chosen})


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['calibrate','tune']); p.add_argument('--train',type=Path,default=TRAIN); p.add_argument('--test',type=Path,default=TEST); p.add_argument('--out',type=Path,default=ROOT/'results/stage8'); p.add_argument('--xml',type=Path,default=ROOT/'models/arm_2d.xml'); args=p.parse_args()
    (calibrate if args.action=='calibrate' else tune)(args)

if __name__=='__main__': main()
