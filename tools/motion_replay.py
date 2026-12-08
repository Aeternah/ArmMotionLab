#!/usr/bin/env python3
"""Optical/camera geometric flexion -> planar servo-driven MuJoCo replay.
Not an independent validation of camera, full 3D motion or IMU hardware.
"""
import argparse,csv,io,json,time
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd


def flexion(s,e,w):
    u=s-e; v=w-e
    den=np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)
    cos=np.divide(np.sum(u*v,axis=-1),den,out=np.full_like(den,np.nan),where=den>1e-8)
    return 180-np.degrees(np.arccos(np.clip(cos,-1,1)))


def optical(zpath,take,side):
    with ZipFile(zpath) as z:
        candidates=[n for n in z.namelist() if n.startswith(take+'/') and n.count('/')==1 and Path(n).name.lower().startswith('toma') and n.lower().endswith('.csv')]
        if len(candidates)!=1: raise ValueError(f'Expected one optical CSV: {candidates}')
        with z.open(candidates[0]) as raw:
            f=io.TextIOWrapper(raw,encoding='utf-8-sig',newline='')
            rows=csv.reader(f); head=[]
            for row in rows:
                head.append(row)
                if row and row[0].strip()=='Frame': break
                if len(head)>20: raise ValueError('No Frame header')
            else: raise ValueError('No Frame header')
            info=dict(zip(head[0][::2],head[0][1::2])); names=next(r for r in head if len(r)>1 and r[1].strip()=='Name')
            kinds=next(r for r in head if 'Position' in r and 'Rotation' in r)
            types=next(r for r in head if len(r)>1 and r[1].strip()=='Type')
            if info.get('Coordinate Space','').lower()!='global': raise ValueError('Expected global bone positions')
            scale={'centimeters':.01,'meters':1.,'millimeters':.001}.get(info.get('Length Units','').lower())
            if scale is None: raise ValueError('Unknown length units')
            ids=[]; prefix='L' if side=='left' else 'R'
            for bone in ('UArm','FArm','Hand'):
                for axis in 'XYZ':
                    matches=[i for i in range(2,len(head[-1])) if i<len(names) and i<len(kinds) and i<len(types) and types[i]=='Bone' and names[i].split(':')[-1]==prefix+bone and kinds[i]=='Position' and head[-1][i]==axis]
                    if len(matches)!=1: raise ValueError(f'{prefix+bone} {axis}: columns {matches}')
                    ids.append(matches[0])
            def val(r,i):
                try: return float(r[i])
                except (ValueError,IndexError): return np.nan
            data=np.array([[val(r,i) for i in [1,*ids]] for r in rows if r and r[0].strip()],dtype=float)
    t=data[:,0]; xyz=data[:,1:].reshape(-1,3,3)*scale
    q=flexion(xyz[:,0],xyz[:,1],xyz[:,2]); lengths=np.linalg.norm(np.diff(xyz,axis=1),axis=2)
    return t,q,{'optical_file':candidates[0],'bone_positions':'UArm, FArm, Hand; geometric flexion, not Euler component','median_segment_lengths_m':np.nanmedian(lengths,axis=0).tolist()}


def choose_segment(t,q,start,duration,max_gap):
    t=np.asarray(t,float); q=np.asarray(q,float)
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0): raise ValueError('Timestamps must be finite and increasing')
    mask=np.isfinite(q)&(q>=0)&(q<=180)&(t>=start)&(t<=start+duration)
    idx=np.flatnonzero(mask)
    if len(idx)<2: raise ValueError('Not enough valid samples in selected time interval')
    chunks=np.split(idx,np.flatnonzero(np.diff(t[idx])>max_gap)+1)
    chosen=max(chunks,key=lambda x:t[x[-1]]-t[x[0]])
    if t[chosen[-1]]-t[chosen[0]]<1: raise ValueError('No valid segment at least 1s; change start/duration or capture framing')
    return t[chosen],q[chosen]


def run(a):
    import mujoco
    from armbench.imu import simulate_imu
    if a.camera_csv:
        d=pd.read_csv(a.camera_csv); t=d.time_s.to_numpy(); q=d[a.angle_column].to_numpy(); q=np.where(d.valid.to_numpy()==1,q,np.nan); info={'camera_csv':str(a.camera_csv)}; gap=.25
    else:
        archives=list(Path('datasets/professional').glob('*.zip'))
        if not a.archive and len(archives)!=1: raise ValueError('Use --archive to select dataset ZIP')
        t,q,info=optical(a.archive or archives[0],a.take,a.side); gap=.12
    t0=t[0]; t=t-t0
    ts,qs=choose_segment(t,q,a.start,a.duration,gap)
    model=mujoco.MjModel.from_xml_path('models/arm_2d.xml'); d=mujoco.MjData(model)
    dt=float(model.opt.timestep); stride=round(.01/dt)
    if stride<1 or not np.isclose(stride*dt,.01): raise ValueError('Expected model timestep dividing 0.01s')
    eid=model.joint('elbow').id; sid=model.joint('shoulder').id; eq=int(model.jnt_qposadr[eid]); sq=int(model.jnt_qposadr[sid]); lo,hi=np.degrees(model.jnt_range[eid]); d.qpos[eq]=np.radians(np.clip(qs[0],lo,hi)); d.ctrl[:]=[0,d.qpos[eq]]; mujoco.mj_forward(model,d)
    rows=[]; accel=[]; gyro=[]
    viewer=None
    if a.view:
        import mujoco.viewer as mjviewer
        viewer=mjviewer.launch_passive(model,d)
    wall=time.monotonic(); n=int(np.floor((ts[-1]-ts[0])/.01))
    try:
        for i in range(n):
            if viewer and not viewer.is_running(): break
            for j in range(stride):
                stamp=ts[0]+(i*stride+j+1)*dt
                target=float(np.interp(stamp,ts,qs)); command=float(np.clip(target,lo,hi)); d.ctrl[:]=[0,np.radians(command)]; mujoco.mj_step(model,d)
            mujoco.mj_forward(model,d)
            rows.append([stamp,target,command,np.degrees(d.qpos[eq]),np.degrees(d.qpos[sq]),np.degrees(d.qpos[eq]+d.qpos[sq])]); accel.append(d.sensor('imu_accel').data.copy()); gyro.append(d.sensor('imu_gyro').data.copy())
            if viewer:
                viewer.sync(); time.sleep(max(0,wall+(i+1)*.01-time.monotonic()))
    finally:
        if viewer: viewer.close()
    if not rows: raise RuntimeError('No simulation samples')
    r=np.array(rows); acc=np.array(accel); gyr=np.array(gyro); noisy=simulate_imu(acc,gyr)
    a.out.mkdir(parents=True,exist_ok=False)
    cols=['source_time_s','source_flexion_deg','clipped_command_deg','sim_elbow_deg','sim_shoulder_deg','sim_forearm_orientation_deg']
    out=pd.DataFrame(r,columns=cols)
    for key,arr in [('ideal_accel_mps2',acc),('ideal_gyro_rad_s',gyr),('raw_accel_mps2',noisy['accel_raw_mps2']),('raw_gyro_rad_s',noisy['gyro_raw_rads'])]:
        for i,axis in enumerate('xyz'): out[f'{key}_{axis}']=arr[:,i]
    out.to_csv(a.out/'samples.csv',index=False)
    err=r[:,3]-r[:,2]; report={**info,'scope':'Planar servo tracking of imposed geometric flexion; not independent validation or full 3D motion; fixed shoulder command; virtual sensor errors illustrative.','source_window_s':[float(ts[0]),float(ts[-1])],'simulated_rows':len(r),'source_rows_in_segment':len(ts),'sample_rate_hz':100,'target_clipped_percent':float(100*np.mean(np.abs(r[:,1]-r[:,2])>1e-8)),'servo_rmse_vs_clipped_command_deg':float(np.sqrt(np.mean(err**2))),'servo_within_5deg_of_command_percent':float(100*np.mean(abs(err)<=5)),'servo_rmse_vs_unclipped_source_deg':float(np.sqrt(np.mean((r[:,3]-r[:,1])**2)))}
    (a.out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,1,figsize=(12,8),sharex=True)
    for i in [1,2,3,4]: axs[0].plot(r[:,0],r[:,i],label=cols[i]);
    axs[0].set_ylabel('Angle (deg)'); axs[0].legend(ncol=2)
    for ax,ideal,raw,label in [(axs[1],acc,noisy['accel_raw_mps2'],'Accel (m/s²)'),(axs[2],gyr,noisy['gyro_raw_rads'],'Gyro (rad/s)')]:
        for i,axis in enumerate('xyz'): ax.plot(r[:,0],ideal[:,i],label=f'ideal {axis}'); ax.plot(r[:,0],raw[:,i],alpha=.45,linestyle='--',label=f'raw {axis}')
        ax.set_ylabel(label); ax.legend(ncol=3,fontsize=8)
    axs[-1].set_xlabel('Source time (s)'); fig.tight_layout(); fig.savefig(a.out/'replay.png',dpi=140); plt.close(fig); print(json.dumps(report,indent=2))

if __name__=='__main__':
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',type=Path); p.add_argument('--take',default='Take6'); p.add_argument('--side',choices=['left','right'],default='left'); p.add_argument('--camera-csv',type=Path); p.add_argument('--angle-column',choices=['flexion_2d_deg','flexion_3d_deg'],default='flexion_3d_deg'); p.add_argument('--start',type=float,default=30); p.add_argument('--duration',type=float,default=30); p.add_argument('--out',type=Path,default=Path('results/replay/optical1')); p.add_argument('--view',action='store_true'); a=p.parse_args(); run(a)
