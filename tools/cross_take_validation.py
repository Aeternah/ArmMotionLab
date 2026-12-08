#!/usr/bin/env python3
"""Frozen Take3 parameters on other records. No fitting to optical/IMU agreement."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from datetime import datetime,timezone,timedelta
import numpy as np
import pandas as pd
from itertools import permutations
from optical_imu_validation import optical,imu,predict,interp,smooth,metric,G


def mapping(z,take):
    # Device identity only: compare author paired IMU features against their source rows.
    # This is not a timing correction and never uses optical targets.
    with z.open(f'{take}/df_final.csv') as f: df=pd.read_csv(f)
    ids=sorted({Path(n).name.split('_')[0] for n in z.namelist() if n.startswith(f'{take}/Acc/Trimmed/') and n.endswith('.csv')})
    roles=['chest','Rarm','Larm']; cost=np.zeros((3,3))
    if len(ids)!=3: raise ValueError(f'Expected three IMUs: {ids}')
    for i,ident in enumerate(ids):
        _,a,_=imu(z,take,ident,'Acc'); _,w,_=imu(z,take,ident,'Gyro')
        if len(a)!=len(df) or len(w)!=len(df): raise ValueError('Role matching row count mismatch')
        x=np.column_stack([a,w]); x=smooth(x); good=np.isfinite(x).all(axis=1)
        for j,r in enumerate(roles):
            y=df[[f'{r}_{v}' for v in ['ax','ay','az','wx','wy','wz']]].to_numpy(float)*np.array([G]*3+[np.pi/180]*3)
            if not np.isfinite(y).all(): raise ValueError('Nonfinite published IMU features')
            scale=np.maximum(y.std(axis=0),[.1]*3+[.05]*3)
            cost[j,i]=np.sqrt(np.mean(((x[good]-y[good])/scale)**2))
    rank=sorted((sum(cost[j,k] for j,k in enumerate(p)),p) for p in permutations(range(3)))
    order=rank[0][1]; chosen={r:ids[k] for r,k in zip(roles,order)}
    scores={r:float(cost[j,k]) for j,(r,k) in enumerate(zip(roles,order))}
    return chosen,scores,float(rank[1][0]-rank[0][0])


def direction(p,m,mask):
    x,y=p[mask],m[mask]; den=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1); good=den>1e-8
    if not good.any(): return None
    a=np.degrees(np.arccos(np.clip(np.sum(x[good]*y[good],axis=1)/den[good],-1,1)))
    return {'rows':len(a),'median_deg':float(np.median(a)),'p95_deg':float(np.percentile(a,95)), 'within_5deg_percent':float(100*np.mean(a<=5))}


def score(p,m,mask,dynamic):
    valid=mask&np.isfinite(p).all(axis=1)&np.isfinite(m).all(axis=1)
    if valid.sum()<30: raise ValueError('Insufficient overlapping observations')
    sub=valid&dynamic
    return {'coverage_percent':float(100*valid.sum()/mask.sum()),'all':metric(p,m,valid),'dynamic_subset':metric(p,m,sub) if sub.sum()>=30 else None,'direction':direction(p,m,valid)},valid


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',type=Path); p.add_argument('--out',type=Path,default=Path('results/stage11/cross_take')); a=p.parse_args()
    archives=list(Path('datasets/professional').glob('*.zip'))
    if not a.archive and len(archives)!=1: p.error('Specify --archive')
    r9=json.loads(Path('results/stage9/optical_imu/metrics.json').read_text()); r10=json.loads(Path('results/stage10/gravity/metrics.json').read_text())
    if r9['take']!='Take3' or r9['side']!='left' or r9['sensor_id']!='F8DC' or r10['take']!='Take3' or r10['sensor']!='F8DC' or r10['selected_gravity_axis']!='-Z': raise ValueError('Expected original Take3 Stage9 and corrected Stage10 reports')
    rot=np.array(r9['rotation_bone_to_sensor_matrix']); lag=float(r9['lag_s_measured_at_optical_t_plus_lag']); tz=float(r9['timezone_assumption_hours'])
    if rot.shape!=(3,3) or not np.allclose(rot@rot.T,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(rot),1): raise ValueError('Bad rotation')
    report={'scope':'Cross-record transfer of fixed Take3 gravity, mounting rotation and lag, no refitting. Same participant, mounting may change. Author IMU features used only to verify device identity. Offline smoothed kinematic prediction, not MuJoCo dynamics or camera accuracy.', 'frozen':{'gravity':[0,0,-G],'rotation':rot.tolist(),'lag_s':lag,'timezone_hours':tz,'sensor':'F8DC','side':'left','dynamic_thresholds':'gyro norm >= 0.5 rad/s; abs(accel norm - g) >= 0.5 m/s2'},'takes':{}}
    a.out.mkdir(parents=True,exist_ok=True)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    with ZipFile(a.archive or archives[0]) as z:
        for take in ['Take1','Take2','Take4','Take5','Take6']:
            print('Checking',take,flush=True); entry={}; report['takes'][take]=entry
            try:
                roles,cost,margin=mapping(z,take); entry.update({'role_mapping':roles,'mapping_cost':cost,'mapping_margin':margin})
                if roles['Larm']!='F8DC' or max(cost.values())>.6 or margin<.1: raise ValueError('Device mapping uncertain or differs from Take3; frozen transfer skipped')
                t,pos,q,info,path=optical(z,take,'left'); ta,acc,_=imu(z,take,'F8DC','Acc'); tg,gyro,_=imu(z,take,'F8DC','Gyro')
                epoch=datetime.strptime(info['Capture Start Time'],'%Y-%m-%d %I.%M.%S.%f %p').replace(tzinfo=timezone(timedelta(hours=tz))).timestamp(); ta-=epoch; tg-=epoch
                if max(abs(ta[0]),abs(tg[0]))>5: raise ValueError('Optical/IMU start metadata differ by >5s')
                pa,pg=predict(pos,q,np.array([0.,0.,-G])); pa=pa@rot.T; pg=pg@rot.T
                ma=smooth(interp(ta,acc,t+lag)); mg=smooth(interp(tg,gyro,t+lag)); mask=(t>=2)&(t<t[-1]-2)
                aa,am=score(pa,ma,mask,np.abs(np.linalg.norm(ma,axis=1)-G)>=.5); gg,gm=score(pg,mg,mask,np.linalg.norm(mg,axis=1)>=.5)
                entry.update({'status':'ok','optical_file':path,'accel':aa,'gyro':gg})
                fig,ax=plt.subplots(2,1,figsize=(11,6),sharex=True)
                for axis,pred,real,valid,title in [(ax[0],pa,ma,am,'Specific force (m/s²)'),(ax[1],pg,mg,gm,'Angular velocity (rad/s)')]:
                    for j,c in enumerate('XYZ'):
                        line,=axis.plot(t,np.where(valid,real[:,j],np.nan),lw=.8,label=c+' measured'); axis.plot(t,np.where(valid,pred[:,j],np.nan),color=line.get_color(),ls='--',lw=.8,label=c+' predicted')
                    axis.set_ylabel(title); axis.legend(ncol=3,fontsize=7); axis.grid(alpha=.2)
                ax[1].set_xlabel('Optical time (s)'); fig.suptitle(take+' | frozen Take3 parameters'); fig.tight_layout(); fig.savefig(a.out/f'{take}.png',dpi=120); plt.close(fig)
            except (ValueError,KeyError,StopIteration) as exc: entry.update({'status':'skipped','reason':str(exc)})
    (a.out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)); print(json.dumps(report,indent=2,allow_nan=False))
    valid={k:v for k,v in report['takes'].items() if v['status']=='ok'}
    if valid:
        fig,ax=plt.subplots(1,2,figsize=(10,4));
        for axis,key,unit in [(ax[0],'accel','m/s²'),(ax[1],'gyro','rad/s')]:
            axis.bar(list(valid),[v[key]['all']['vector_rmse'] for v in valid.values()]); axis.set_ylabel('Vector RMSE ('+unit+')'); axis.set_title(key); axis.grid(axis='y',alpha=.2)
        fig.suptitle('Frozen parameters: cross-record transfer'); fig.tight_layout(); fig.savefig(a.out/'summary.png',dpi=140); plt.close(fig)
    print('Saved:',a.out)

if __name__=='__main__': main()
