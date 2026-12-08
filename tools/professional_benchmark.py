#!/usr/bin/env python3
"""Laboratory dataset audit, offline DSP and a simple held-out regression baseline."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
from itertools import permutations
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, sosfilt, welch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FS = 50.0
G = 9.80665
ROLES = ('chest', 'Rarm', 'Larm')
TARGET = ('L_elbow_z', 'R_elbow_z')
COLS = [f'{r}_{v}' for r in ROLES for v in ('ax','ay','az','wx','wy','wz')]
LAGS = (0, 5, 10, 25)


def read(z, path):
    with z.open(path) as f:
        return pd.read_csv(f)


def array(df, cols):
    a = df.loc[:, list(cols)].to_numpy(dtype=float)
    if not np.isfinite(a).all():
        raise ValueError(f'Non-finite data in {cols}')
    return a


def lowpass(a, causal=False):
    sos = butter(5, 5, fs=FS, output='sos')
    return (sosfilt if causal else sosfiltfilt)(sos, a, axis=0)


def signal(z, path, unit, scale):
    df = read(z, path)
    t = array(df, ['epoc (ms)'])[:, 0] / 1000
    x = array(df, [f'{c}-axis ({unit})' for c in 'xyz']) * scale
    d = np.diff(t)
    if len(d) == 0 or np.any(d <= 0):
        raise ValueError(f'Non-increasing time: {path}')
    return t, x, {'rows': len(t), 'median_hz': float(1/np.median(d)),
                  'mean_hz': float((len(t)-1)/(t[-1]-t[0])),
                  'max_gap_ms': float(1000*d.max()), 'start_epoch_s': float(t[0])}


def feature_matrix(x):
    # Causal finite history, even though offline low-pass variant uses future samples.
    start = max(LAGS)
    return np.concatenate([x[start-k:len(x)-k] for k in LAGS], axis=1)


def ridge_fit(x, y, penalty=0.01):
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd < 1e-10, 1, sd)
    q = (x-mu)/sd
    ym = y.mean(axis=0)
    w = np.linalg.solve(q.T@q/len(q) + penalty*np.eye(q.shape[1]), q.T@(y-ym)/len(q))
    return lambda v: ((v-mu)/sd)@w+ym


def scores(y, p):
    e = p-y
    return {name: {'mae_deg': float(np.mean(abs(e[:, i]))),
                   'rmse_deg': float(np.sqrt(np.mean(e[:, i]**2))),
                   'within_5deg_percent': float(100*np.mean(abs(e[:, i])<=5)),
                   'within_10deg_percent': float(100*np.mean(abs(e[:, i])<=10)),
                   'reference_min_deg': float(y[:,i].min()), 'reference_max_deg': float(y[:,i].max())}
            for i,name in enumerate(TARGET)}


def power_high(x):
    f,p = welch(x, fs=FS, nperseg=min(512,len(x)), axis=0)
    return float(p[f>5].sum()/max(p.sum(), 1e-30))


def load_take(z, take):
    final = read(z, f'{take}/df_final.csv')
    labels = read(z, f'{take}/df_angles.csv')
    y = array(labels, TARGET)
    if len(final)!=len(y):
        raise ValueError(f'{take}: df_final rows {len(final)} != df_angles rows {len(y)}; no automatic trimming')
    published = array(final, COLS) * np.tile([G]*3+[np.pi/180]*3, 3)
    # Author's paired final/angle tables have no timestamps; alignment relies on their documentation.
    info = {'rows': len(y), 'nominal_duration_s': len(y)/FS, 'streams': {}, 'warnings': []}
    files = z.namelist()
    streams = {}
    for kind,unit,scale in [('Acc','g',G),('Gyro','deg/s',np.pi/180)]:
        matches = [p for p in files if p.startswith(f'{take}/{kind}/Trimmed/') and p.endswith('.csv')]
        for path in matches:
            ident = Path(path).name.split('_')[0]
            key = f'{ident}/{kind}'
            if key in streams:
                raise ValueError(f'Duplicate stream {key}')
            t,x,stats = signal(z,path,unit,scale)
            streams[key]=(t,x)
            info['streams'][key]=stats
    ids = sorted({k.split('/')[0] for k in streams})
    info['raw_mocap_candidates'] = [p for p in files if p.startswith(take+'/') and p.count('/')==1 and p.endswith('.csv') and not p.endswith(('df_final.csv','df_angles.csv'))]
    if len(ids)!=3 or len(streams)!=6 or any(len(t)!=len(y) for t,x in streams.values()):
        info['warnings'].append('Raw stream count/length mismatch; raw benchmark disabled for this take.')
        return published,y,None,info
    # No time-based shift fitting against optical targets. Audit timestamps of author-trimmed rows.
    times=np.stack([t for t,x in streams.values()],axis=1)
    skew=np.ptp(times,axis=1)
    info['imu_row_epoch_skew_ms']={'median':float(1000*np.median(skew)), 'p95':float(1000*np.percentile(skew,95)), 'max':float(1000*skew.max())}
    if any(abs(s['mean_hz']-FS)>1 or s['max_gap_ms']>60 for s in info['streams'].values()) or np.percentile(skew,95)>0.04:
        info['warnings'].append('Timing outside chosen audit thresholds; raw benchmark disabled for this take.')
        return published,y,None,info
    candidates={i:np.column_stack([streams[i+'/Acc'][1],streams[i+'/Gyro'][1]]) for i in ids}
    # Find device roles using published IMU features ONLY, never optical labels.
    # The authors' final features are filtered, so compare our independently filtered data.
    filtered={i:lowpass(x) for i,x in candidates.items()}
    cost=np.empty((3,3))
    for j in range(3):
        p=published[:,6*j:6*j+6]
        scale=np.maximum(p.std(axis=0),[0.1]*3+[0.01]*3)
        for k,i in enumerate(ids):
            cost[j,k]=np.sqrt(np.mean(((filtered[i]-p)/scale)**2))
    ranked=sorted((sum(cost[j,k] for j,k in enumerate(order)),order) for order in permutations(range(3)))
    order=ranked[0][1]
    info['role_mapping']={r:ids[k] for r,k in zip(ROLES,order)}
    info['mapping_normalized_rmse']={r:float(cost[j,k]) for j,(r,k) in enumerate(zip(ROLES,order))}
    if max(cost[j,k] for j,k in enumerate(order))>0.5 or ranked[1][0]-ranked[0][0]<0.1:
        info['warnings'].append('Role matching is weak/ambiguous; raw benchmark disabled for this take.')
        return published,y,None,info
    raw=np.column_stack([candidates[ids[k]] for k in order])
    info['high_frequency_power_fraction']={
        'acc_raw':power_high(raw[:,[0,1,2,6,7,8,12,13,14]]),
        'acc_filtered':power_high(lowpass(raw)[:,[0,1,2,6,7,8,12,13,14]]),
        'gyro_raw':power_high(raw[:,[3,4,5,9,10,11,15,16,17]]),
        'gyro_filtered':power_high(lowpass(raw)[:,[3,4,5,9,10,11,15,16,17]])}
    return published,y,raw,info


def run(path,out):
    out.mkdir(parents=True,exist_ok=True)
    data={}
    info={}
    with ZipFile(path) as z:
        for take in [f'Take{i}' for i in range(1,7)]:
            print('Reading',take,flush=True)
            data[take]=load_take(z,take)
            info[take]=data[take][3]
    train=[f'Take{i}' for i in range(1,5)]
    report={'source_doi':'10.5281/zenodo.15778950','article_doi':'10.3390/electronics14153039',
            'scope':'Empirical IMU regression baseline, not validation of MuJoCo, camera or MPU-6050 hardware.',
            'alignment':'Author-provided row pairing; no optical timestamps in df_angles. Raw epoch skew checks IMU-to-IMU only.',
            'split':{'train':train,'validation':'Take5','test':'Take6'},'sample_rate_nominal_hz':FS,
            'lag_samples':LAGS,'ridge_penalty':0.01,'take_audit':info,'models':{}}
    variants={'published_filtered':{t:v[0] for t,v in data.items()}}
    if all(v[2] is not None for v in data.values()):
        variants['own_unfiltered']={t:v[2] for t,v in data.items()}
        variants['own_lowpass_offline']={t:lowpass(v[2]) for t,v in data.items()}
    else:
        report['raw_limitation']='At least one raw audit failed. No raw regression results produced; inspect take_audit.'
    y={t:v[1][max(LAGS):] for t,v in data.items()}
    train_y=np.concatenate([y[t] for t in train])
    preds={}
    for name,xx in variants.items():
        x={t:feature_matrix(v) for t,v in xx.items()}
        model=ridge_fit(np.concatenate([x[t] for t in train]),train_y)
        report['models'][name]={}
        for t in ('Take5','Take6'):
            p=model(x[t]); report['models'][name][t]=scores(y[t],p)
            if t=='Take6': preds[name]=p
    constant=np.broadcast_to(train_y.mean(axis=0),y['Take6'].shape)
    report['constant_baseline_test']=scores(y['Take6'],constant)
    n=len(y['Take6']); time=(np.arange(n)+max(LAGS))/FS
    pred_df=pd.DataFrame({'time_nominal_s':time})
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True)
    for i,ax in enumerate(axes):
        name=TARGET[i]; pred_df[name+'_reference_deg']=y['Take6'][:,i]
        ax.plot(time,y['Take6'][:,i],label='OptiTrack reference',lw=1.3)
        for v,p in preds.items():
            pred_df[name+'_'+v+'_deg']=p[:,i]
            ax.plot(time,p[:,i],label=v,alpha=.8,lw=.8)
        ax.set_ylabel(name+' (deg)'); ax.legend(loc='upper right'); ax.grid(alpha=.2)
    axes[-1].set_xlabel('Nominal time (s)'); fig.suptitle('Held-out Take6: empirical baseline, not physical simulation')
    fig.tight_layout(); fig.savefig(out/'benchmark.png',dpi=150); plt.close(fig)
    pred_df.to_csv(out/'predictions.csv',index=False)
    raw=data['Take3'][2]
    if raw is not None:
        filtered=lowpass(raw); causal=lowpass(raw,True)
        # Show a 10 s window around the largest wrist angular speed, chosen without labels.
        peak=int(np.argmax(np.linalg.norm(raw[:,9:12],axis=1)))
        start=max(0,min(peak-250,len(raw)-500)); sl=slice(start,start+500); tt=np.arange(len(raw))[sl]/FS
        fig,axs=plt.subplots(2,1,figsize=(12,7),sharex=True)
        for ax,idx,label in zip(axs,[6,9],['Right wrist ax (m/s²)','Right wrist wx (rad/s)']):
            ax.plot(tt,raw[sl,idx],label='Trimmed input',alpha=.7)
            ax.plot(tt,filtered[sl,idx],label='Butterworth 5 Hz offline')
            ax.plot(tt,causal[sl,idx],label='Butterworth 5 Hz causal',alpha=.8)
            ax.set_ylabel(label); ax.legend(); ax.grid(alpha=.2)
        axs[-1].set_xlabel('Nominal time (s)'); fig.tight_layout(); fig.savefig(out/'signals.png',dpi=150); plt.close(fig)
    (out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'models':report['models'],'warnings':{t:v['warnings'] for t,v in info.items()},'constant_baseline_test':report['constant_baseline_test']},indent=2))
    print('Saved to',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path)
    p.add_argument('--out',type=Path,default=Path('results/professional'))
    a=p.parse_args()
    if a.archive is None:
        files=list(Path('datasets/professional').glob('*.zip'))
        if len(files)!=1: p.error('Specify --archive PATH (expected exactly one ZIP)')
        a.archive=files[0]
    run(a.archive,a.out)
