"""Offline video-only kinematics benchmark. MR is development; other actors use frozen settings.
The output predicts magnitudes, not 6-axis sensor readings or MuJoCo dynamics.
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.signal import butter,sosfiltfilt,savgol_filter
from scipy.ndimage import distance_transform_edt
from tnt15_reference_audit import load_archive,SENSORS
from scipy.spatial.transform import Rotation
FS=50.

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))
def scores(a,b,mask):
    a,b=a[mask],b[mask]
    if len(a)<5:raise ValueError('Too few eligible samples')
    return dict(n=len(a),rmse=rmse(a,b),mae=float(np.mean(abs(a-b))),corr=float(np.corrcoef(a,b)[0,1]),peak_pred=float(max(a)),peak_ref=float(max(b)))

def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def fill(x):
    good=np.isfinite(x).all(axis=1); t=np.arange(len(x));
    if good.sum()<10:raise ValueError('Not enough observations')
    return np.stack([np.interp(t,t[good],x[good,i]) for i in range(3)],axis=1),good

def smooth(x,method,param):
    if method=='butter':return sosfiltfilt(butter(4,param,fs=FS,output='sos'),x,axis=0)
    return savgol_filter(x,int(param),3,axis=0)

def predict(el,wr,method,param,fraction,rigid):
    e,w=(smooth(x,method,param) for x in (el,wr)); d=unit(w-e)
    if rigid:
        length=float(np.median(np.linalg.norm(wr-el,axis=1))); p=(e+w)*.5+(fraction-.5)*length*d
    else:p=e+fraction*(w-e)
    # Derivative on centered samples; relative rotation direction ignores axial twist.
    acc=np.gradient(np.gradient(p,1/FS,axis=0),1/FS,axis=0)
    omega=np.arccos(np.clip(np.sum(d[:-1]*d[1:],axis=1),-1,1))*FS
    return np.linalg.norm(acc,axis=1),omega,p

def prepare(path,ref):
    with np.load(path,allow_pickle=False) as data:
        xyz=data['xyz_world']; names=list(data['joint_names']); t=data['t'];
    n=min(len(xyz),len(ref['FreeAcc'])); xyz=xyz[:n]
    if not np.allclose(np.diff(t),1/FS):raise ValueError('unexpected sample spacing')
    result=[]
    for side in ('l','r'):
        el,eg=fill(xyz[:,names.index(side+'elbow')]); wr,wg=fill(xyz[:,names.index(side+'wrist')]); good=eg&wg
        # Same mask for every candidate: observed joints, no distant interpolation in 7-frame neighborhood.
        close=(distance_transform_edt(~eg)<=2)&(distance_transform_edt(~wg)<=2)
        near=np.convolve(close.astype(int),np.ones(7,dtype=int),mode='same')==7
        mask=good&near; mask[:15]=False;mask[-15:]=False
        idx=SENSORS.index(side+'elbow'); a=np.linalg.norm(ref['FreeAcc'][:n,idx],axis=-1)
        q=Rotation.from_quat(ref['Quat'][:n,idx][:,[1,2,3,0]])
        w=np.linalg.norm((q[:-1].inv()*q[1:]).as_rotvec(),axis=-1)*FS
        result.append((side,el,wr,mask,a,w))
    return result

def evaluate(record,cfg,signals=False):
    results={}; curves={}
    for side,el,wr,mask,a,w in record:
        ap,wp,p=predict(el,wr,**cfg)
        wm=mask[:-1]&mask[1:]
        results[side]={'acceleration':scores(ap,a,mask),'angular_rate':scores(wp,w,wm),'coverage_acc_percent':float(100*mask.mean())}
        curves[side]=(ap,wp,a,w,mask,wm,p)
    return (results,curves) if signals else results

def objective(r):
    # Accelerometer RMSE (in m/s²) is the explicit development objective.
    return np.mean([v['acceleration']['rmse'] for v in r.values()])

def main():
    p=argparse.ArgumentParser(); p.add_argument('archive',type=Path);p.add_argument('--optical',type=Path,default=Path('results/tnt15/optical'));p.add_argument('--out',type=Path,default=Path('results/tnt15/benchmark'));p.add_argument('--fit',action='store_true',help='Tune only on MR; writes frozen config');p.add_argument('--config',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    refs=load_archive(a.archive); paths=sorted(a.optical.glob('*_04.npz'))
    records={x.stem:prepare(x,refs[tuple(x.stem.split('_'))]) for x in paths if tuple(x.stem.split('_')) in refs}
    if not records:raise SystemExit('No optical *_04.npz files found')
    baseline=dict(method='butter',param=8.,fraction=.5,rigid=True)
    if a.fit:
        if 'mr_04' not in records:raise SystemExit('MR development trajectory required')
        candidates=[dict(method=m,param=v,fraction=f,rigid=r) for m,vs in [('butter',[3.,4.,5.,6.,7.,8.,10.,12.]),('savgol',[7,9,11,13,15,17,21])] for v in vs for f in [.25,.35,.5,.65,.75] for r in [False,True]]
        ranked=sorted([(objective(evaluate(records['mr_04'],c)),i,c) for i,c in enumerate(candidates)])
        cfg=ranked[0][2]; (a.out/'frozen_config.json').write_text(json.dumps(cfg,indent=2))
    else:
        cfg=json.loads((a.config or a.out/'frozen_config.json').read_text())
    summary={'scope':'Offline video-only magnitude estimates, not MuJoCo or full 6-axis validation. MR used for parameter selection. Other actors held out; no per-actor tuning. First frames aligned per dataset documentation; no lag fit. FreeAcc magnitude and quaternion-derived full angular-rate magnitude are references; optical angular rate excludes axial twist. Fixed common mask excludes boundaries and weakly observed neighborhoods. Interpolation and acausal smoothing are not live processing.','baseline':baseline,'selected':cfg,'records':{}}
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for key,rec in records.items():
        b=evaluate(rec,baseline);r,curves=evaluate(rec,cfg,True)
        summary['records'][key]={'split':'development' if key=='mr_04' else 'held_out','baseline':b,'selected':r}
        fig,ax=plt.subplots(2,2,figsize=(12,7),sharex=True)
        for col,(side,(ap,wp,ar,wr,mask,wm,pos)) in enumerate(curves.items()):
            for row,pred,ref,valid,unitname in [(0,ap,ar,mask,'m/s²'),(1,wp,wr,wm,'rad/s')]:
                t=(np.arange(len(pred))+(0.5 if row else 0))/FS
                ax[row,col].plot(t,np.where(valid,ref,np.nan),label='XSens reference');ax[row,col].plot(t,np.where(valid,pred,np.nan),label='Video estimate');ax[row,col].set_ylabel(unitname);ax[row,col].set_title(('Left' if side=='l' else 'Right')+(' acceleration' if row==0 else ' angular rate'));ax[row,col].legend();ax[row,col].grid(alpha=.25)
            ax[1,col].set_xlabel('Time (s)')
        fig.suptitle(key+' | '+summary['records'][key]['split']);fig.tight_layout();fig.savefig(a.out/(key+'.png'),dpi=140);plt.close(fig)
    (a.out/'metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False));print(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__':main()
