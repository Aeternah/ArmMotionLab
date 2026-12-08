#!/usr/bin/env python3
"""IMU-to-IMU timestamp audit; independent of optical labels. No claim of optical alignment."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def resample(t,x,grid,max_gap=.06):
    if len(t)<2 or np.any(np.diff(t)<=0) or not np.isfinite(t).all() or not np.isfinite(x).all(): raise ValueError('Invalid stream')
    k=np.clip(np.searchsorted(t,grid,side='right')-1,0,len(t)-2)
    good=(grid>=t[0])&(grid<=t[-1])&((t[k+1]-t[k])<=max_gap)
    y=np.column_stack([np.interp(grid,t,x[:,j]) for j in range(x.shape[1])]); y[~good]=np.nan
    return y,good


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',type=Path); p.add_argument('--take',default='Take3'); p.add_argument('--out',type=Path,default=Path('results/professional/timing')); a=p.parse_args()
    path=a.archive or next(Path('datasets/professional').glob('*.zip')); a.out.mkdir(parents=True,exist_ok=True)
    streams={}; info={}; headers={}
    with ZipFile(path) as z:
        for name in z.namelist():
            if not name.startswith(a.take+'/') or not name.endswith('.csv'): continue
            parts=name.split('/')
            if len(parts)==2 and not parts[-1].startswith('df_'):
                with z.open(name) as f: headers[name]=[f.readline().decode('utf-8-sig',errors='replace').strip()[:2500] for _ in range(8)]
            if len(parts)!=4 or parts[1] not in ('Acc','Gyro') or parts[2]!='Trimmed': continue
            kind=parts[1]; ident=parts[-1].split('_')[0]; unit,scale=('g',9.80665) if kind=='Acc' else ('deg/s',np.pi/180)
            with z.open(name) as f: df=pd.read_csv(f)
            t=df['epoc (ms)'].to_numpy(float)/1000; x=df[[f'{c}-axis ({unit})' for c in 'xyz']].to_numpy(float)*scale
            if len(t)<2 or np.any(np.diff(t)<=0) or not np.isfinite(t).all() or not np.isfinite(x).all(): raise ValueError(f'Invalid stream: {name}')
            key=ident+'_'+kind
            if key in streams: raise ValueError('Duplicate '+key)
            streams[key]=(t,x)
    if len(streams)!=6: raise ValueError(f'Expected 6 streams, got {list(streams)}')
    origin=min(t[0] for t,x in streams.values()); streams={k:(t-origin,x) for k,(t,x) in streams.items()}
    lo=max(t[0] for t,x in streams.values()); hi=min(t[-1] for t,x in streams.values()); grid=np.arange(lo,hi,1/50)
    if len(grid)<2: raise ValueError('No overlap')
    output={'time_s':grid}; masks=[]
    fig,axs=plt.subplots(3,1,figsize=(11,9))
    for key,(t,x) in sorted(streams.items()):
        y,good=resample(t,x,grid); masks.append(good); d=np.diff(t)
        info[key]={'rows':len(t),'mean_hz':float((len(t)-1)/(t[-1]-t[0])),'median_hz':float(1/np.median(d)),'max_gap_ms':float(d.max()*1000),'gaps_over_60ms':int((d>.06).sum()),'valid_grid_percent':float(100*good.mean())}
        axs[0].plot(np.arange(len(t))/50,(t-t[0]-np.arange(len(t))/50)*1000,label=key)
        idx=1 if key.endswith('_Acc') else 2
        axs[idx].plot(grid,np.linalg.norm(y,axis=1),label=key)
        for j,c in enumerate('xyz'): output[f'{key}_{c}']=y[:,j]
    output['all_valid']=np.logical_and.reduce(masks).astype(int)
    for ax,ylabel in zip(axs,['Timestamp drift vs nominal (ms)','Specific force norm (m/s²)','Angular speed norm (rad/s)']): ax.set(xlabel='Time (s)',ylabel=ylabel); ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.suptitle(a.take+' — common recorded IMU epoch only; no optical alignment'); fig.tight_layout(); fig.savefig(a.out/'signals.png',dpi=150); plt.close(fig)
    pd.DataFrame(output).to_csv(a.out/'imu_common_grid.csv',index=False)
    report={'take':a.take,'scope':'Interpolation assumes epoch values share a clock; cannot prove physical simultaneity or optical alignment. Gaps over 60ms are masked. No accuracy metric.','common_grid_hz':50,'grid_rows':len(grid),'all_valid_percent':float(100*np.mean(output['all_valid'])),'streams':info,'optical_csv_header_preview':headers}
    (a.out/'timing.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)); print(json.dumps(report,indent=2,ensure_ascii=False)); print('Saved:',a.out)

if __name__=='__main__': main()
