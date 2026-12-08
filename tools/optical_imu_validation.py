#!/usr/bin/env python3
"""OptiTrack 3D kinematic IMU prediction vs real wrist IMU, offline.
No claim of MuJoCo dynamics or hardware MPU-6050 validation.
"""
import argparse, csv, io, json
from datetime import datetime, timezone, timedelta
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

G=9.80665
DT=.02
WINDOW=11


def optical(z,take,side):
    paths=[n for n in z.namelist() if n.startswith(take+'/') and n.count('/')==1 and Path(n).name.lower().startswith('toma') and n.lower().endswith('.csv')]
    if len(paths)!=1: raise ValueError(f'Expected one Motive CSV: {paths}')
    with z.open(paths[0]) as raw:
        rows=csv.reader(io.TextIOWrapper(raw,encoding='utf-8-sig',newline='')); head=[]
        for r in rows:
            head.append(r)
            if r and r[0].strip()=='Frame': break
            if len(head)>20: raise ValueError('Missing Frame header')
        info=dict(zip(head[0][::2],head[0][1::2])); names=next(r for r in head if len(r)>1 and r[1]=='Name'); kinds=next(r for r in head if 'Position' in r and 'Rotation' in r); types=next(r for r in head if len(r)>1 and r[1]=='Type'); axes=head[-1]
        if info.get('Coordinate Space','').lower()!='global' or info.get('Rotation Type','').lower()!='quaternion': raise ValueError('Expected global quaternion export')
        scale={'centimeters':.01,'meters':1.,'millimeters':.001}[info['Length Units'].lower()]
        prefix='L' if side=='left' else 'R'
        def columns(bone,kind,coords):
            result=[]
            for axis in coords:
                match=[i for i in range(2,min(len(names),len(kinds),len(types),len(axes))) if types[i]=='Bone' and names[i].split(':')[-1]==prefix+bone and kinds[i]==kind and axes[i]==axis]
                if len(match)!=1: raise ValueError(f'{bone} {kind} {axis}: {match}')
                result+=match
            return result
        ids=[1,*columns('Hand','Position','XYZ'),*columns('FArm','Rotation','XYZW')]
        def val(r,i):
            try: return float(r[i])
            except (ValueError,IndexError): return np.nan
        arr=np.array([[val(r,i) for i in ids] for r in rows if r and r[0].strip()],float)
    t=arr[:,0]; pos=arr[:,1:4]*scale; quat=arr[:,4:8]
    if not np.isfinite(t).all() or not np.allclose(np.diff(t),DT,atol=.0002,rtol=0): raise ValueError('Optical timestamps not on 50 Hz grid')
    if abs(t[0])>.021: raise ValueError(f'Unexpected optical first relative timestamp: {t[0]}')
    return t,pos,quat,info,paths[0]


def imu(z,take,ident,kind):
    unit,scale=('g',G) if kind=='Acc' else ('deg/s',np.pi/180)
    paths=[n for n in z.namelist() if n.startswith(f'{take}/{kind}/Trimmed/{ident}_') and n.endswith('.csv')]
    if len(paths)!=1: raise ValueError(f'Expected one {ident} {kind}: {paths}')
    with z.open(paths[0]) as f: df=pd.read_csv(f)
    t=df['epoc (ms)'].to_numpy(float)/1000.; x=df[[f'{c}-axis ({unit})' for c in 'xyz']].to_numpy(float)*scale
    if not np.isfinite(t).all() or not np.isfinite(x).all() or np.any(np.diff(t)<=0): raise ValueError('Invalid IMU time or values')
    return t,x,paths[0]


def chunks(mask):
    idx=np.flatnonzero(mask)
    return np.split(idx,np.flatnonzero(np.diff(idx)>1)+1) if len(idx) else []


def smooth(x):
    out=np.full_like(x,np.nan,dtype=float)
    for i in chunks(np.isfinite(x).all(axis=1)):
        if len(i)<WINDOW: continue
        out[i[5:-5]]=savgol_filter(x[i],WINDOW,3,axis=0)[5:-5]
    return out


def predict(pos,quat,gravity):
    """Wrist point, rigidly mounted sensor orientation approximated by forearm bone."""
    a=np.full_like(pos,np.nan); w=np.full_like(pos,np.nan)
    valid=np.isfinite(pos).all(axis=1)&np.isfinite(quat).all(axis=1)&(np.linalg.norm(quat,axis=1)>.5)
    for i in chunks(valid):
        if len(i)<WINDOW+2: continue
        r=Rotation.from_quat(quat[i]); aw=savgol_filter(pos[i],WINDOW,3,deriv=2,delta=DT,axis=0)
        a[i[5:-5]]=r[5:-5].inv().apply(aw[5:-5]-gravity)
        # Relative rotation between neighbours, expressed in world then center-local frame.
        world=(r[2:]*r[:-2].inv()).as_rotvec()/(2*DT)
        w[i[1:-1]]=r[1:-1].inv().apply(world)
    return smooth(a),smooth(w)


def interp(t,x,q):
    k=np.clip(np.searchsorted(t,q,side='right')-1,0,len(t)-2)
    good=(q>=t[0])&(q<=t[-1])&((t[k+1]-t[k])<=.060001)
    y=np.column_stack([np.interp(q,t,x[:,j]) for j in range(3)]); y[~good]=np.nan
    return y


def metric(p,m,mask):
    mask=mask&np.isfinite(p).all(axis=1)&np.isfinite(m).all(axis=1)
    if mask.sum()<30: raise ValueError('Too few evaluation samples')
    p,m=p[mask],m[mask]; pn,mn=np.linalg.norm(p,axis=1),np.linalg.norm(m,axis=1); e=pn-mn
    corr=float(np.corrcoef(pn,mn)[0,1]) if min(pn.std(),mn.std())>1e-10 else None
    return {'rows':int(mask.sum()),'norm_rmse':float(np.sqrt(np.mean(e**2))),'norm_mae':float(np.mean(abs(e))),'norm_correlation':corr,'vector_rmse':float(np.sqrt(np.mean(np.sum((p-m)**2,axis=1)))),'axis_rmse':np.sqrt(np.mean((p-m)**2,axis=0)).tolist()}


def compare(t,pos,quat,ta,acc,tg,gyr,gravity,fit_end):
    pa,pg=predict(pos,quat,gravity)
    fit=(t>=2)&(t<fit_end-2); test=(t>=fit_end+3)&(t<t[-1]-2)
    if min(fit.sum(),test.sum())<100: raise ValueError('Not enough fit/test time; adjust --fit-end')
    # Fit only a constant lag in first interval. Same support for candidates.
    candidates=np.arange(-1,1.001,DT)
    base=fit&np.isfinite(pg).all(axis=1)
    series=[smooth(interp(tg,gyr,t+d)) for d in candidates]
    common=base & np.logical_and.reduce([np.isfinite(v).all(axis=1) for v in series])
    if common.sum()<100 or np.std(np.linalg.norm(pg[common],axis=1))<.05: raise ValueError('Insufficient motion to estimate time lag')
    target=np.linalg.norm(pg[common],axis=1)
    scores=[float(np.sqrt(np.mean((target-np.linalg.norm(v[common],axis=1))**2))) for v in series]
    ix=int(np.argmin(scores)); lag=float(candidates[ix]); mg=series[ix]; ma=smooth(interp(ta,acc,t+lag))
    # Rotation from bone coordinates to IMU coordinates, using only training gyro.
    f=fit&np.isfinite(pg).all(axis=1)&np.isfinite(mg).all(axis=1)&(np.linalg.norm(pg,axis=1)>.15)
    if f.sum()<100: raise ValueError('Insufficient rotational excitation')
    cross=mg[f].T@pg[f]; u,s,v=np.linalg.svd(cross); fix=np.eye(3); fix[-1,-1]=np.linalg.det(u@v); rot=Rotation.from_matrix(u@fix@v)
    if s[1]/max(s[0],1e-12)<.02: raise ValueError('Rotation fit underdetermined: insufficient motion across axes')
    def apply(x): return x@rot.as_matrix().T
    ag,gg=apply(pa),apply(pg)
    # Compare zero and fitted lag on identical evaluation support, no reference tuning on test.
    za=smooth(interp(ta,acc,t)); zg=smooth(interp(tg,gyr,t))
    am=test&np.isfinite(ma).all(axis=1)&np.isfinite(za).all(axis=1); gm=test&np.isfinite(mg).all(axis=1)&np.isfinite(zg).all(axis=1)
    report={'fit_end_s':fit_end,'test_start_s':fit_end+3,'fit_gyro_rows':int(f.sum()),'lag_s_measured_at_optical_t_plus_lag':lag,'lag_search_boundary':ix in (0,len(candidates)-1),'lag_fit_norm_rmse':scores[ix],'lag_zero_fit_norm_rmse':scores[len(candidates)//2],'rotation_bone_to_sensor_matrix':rot.as_matrix().tolist(),'rotation_fit_singular_values':s.tolist(),'test_gyro_rad_s':metric(gg,mg,gm),'test_accel_mps2':metric(ag,ma,am),'test_gyro_zero_lag_rad_s':metric(gg,zg,gm),'test_accel_zero_lag_mps2':metric(ag,za,am),'test_nominal_rows':int(test.sum())}
    return report,ag,gg,ma,mg,test


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',type=Path); p.add_argument('--take',default='Take3'); p.add_argument('--side',choices=['left','right'],default='left'); p.add_argument('--sensor',default='F8DC'); p.add_argument('--timezone-hours',type=float,default=-4); p.add_argument('--fit-end',type=float,default=120); p.add_argument('--up-axis',choices=['y','z'],default='y'); p.add_argument('--out',type=Path,default=Path('results/stage9/optical_imu')); a=p.parse_args()
    archives=list(Path('datasets/professional').glob('*.zip'))
    if not a.archive and len(archives)!=1: raise ValueError('Select archive with --archive')
    with ZipFile(a.archive or archives[0]) as z:
        t,pos,quat,info,path=optical(z,a.take,a.side); ta,acc,ap=imu(z,a.take,a.sensor,'Acc'); tg,gyr,gp=imu(z,a.take,a.sensor,'Gyro')
    epoch=datetime.strptime(info['Capture Start Time'],'%Y-%m-%d %I.%M.%S.%f %p').replace(tzinfo=timezone(timedelta(hours=a.timezone_hours))).timestamp(); ta=ta-epoch; tg=tg-epoch
    if max(abs(ta[0]),abs(tg[0]))>5: raise ValueError('IMU start >5 s from optical epoch; verify timezone and metadata before comparison')
    gravity=np.array([0.,-G,0.]) if a.up_axis=='y' else np.array([0.,0.,-G])
    report,pa,pg,ma,mg,test=compare(t,pos,quat,ta,acc,tg,gyr,gravity,a.fit_end)
    report.update({'scope':'Offline kinematic prediction from global OptiTrack bone poses vs real wrist IMU; not MuJoCo dynamic validation or MPU-6050 hardware calibration. Same recording held-out time only. Constant mounting rotation and time shift fitted on first interval, no test tuning. Wrist point approximates IMU center; unknown lever arm, soft tissue and clock drift remain.','take':a.take,'side':a.side,'sensor_id':a.sensor,'sensor_mapping':'Take3 F8DC left inferred from prior published feature rows; other takes/sides require verification','optical_file':path,'accel_file':ap,'gyro_file':gp,'gravity_world_mps2':gravity.tolist(),'timezone_assumption_hours':a.timezone_hours,'imu_start_relative_s':[float(ta[0]),float(tg[0])],'filter':'Offline Savitzky-Golay order 3, 11 samples at 50 Hz; derivatives and smoothed signals; edge/gap masking','source_doi':'10.5281/zenodo.15778950'})
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    out={'time_s':t,'test':test.astype(int)}
    for name,x in [('pred_acc',pa),('real_acc',ma),('pred_gyro',pg),('real_gyro',mg)]:
        for j,c in enumerate('xyz'): out[name+'_'+c]=x[:,j]
    pd.DataFrame(out).to_csv(a.out/'signals.csv',index=False)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(4,1,figsize=(13,10),sharex=True)
    for k,(pred,real,label) in enumerate([(pa,ma,'Specific force (m/s²)'),(pg,mg,'Angular speed (rad/s)')]):
        ax[k].plot(t,np.linalg.norm(real,axis=1),label='Measured norm',lw=.8); ax[k].plot(t,np.linalg.norm(pred,axis=1),label='Optical prediction',lw=.8); ax[k].set_ylabel(label)
        ax[k+2].plot(t,np.linalg.norm(pred-real,axis=1),lw=.7,label='Vector residual'); ax[k+2].set_ylabel('Accel error (m/s²)' if k==0 else 'Gyro error (rad/s)')
    for x in ax: x.axvspan(t[0],a.fit_end,color='gray',alpha=.15,label='Fit interval'); x.legend(loc='upper right',fontsize=8); x.grid(alpha=.2)
    ax[-1].set_xlabel('Optical time (s)'); fig.suptitle('Optical kinematics vs measured IMU | shaded: fit only'); fig.tight_layout(); fig.savefig(a.out/'comparison.png',dpi=140); plt.close(fig)
    print(json.dumps(report,indent=2,allow_nan=False)); print('Saved:',a.out)

if __name__=='__main__': main()
