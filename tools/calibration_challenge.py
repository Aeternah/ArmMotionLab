#!/usr/bin/env python3
"""Recalibration under user-injected sensor changes; measured boxing as replay stimulus, not clean ground truth."""
import argparse,json,sys
from pathlib import Path
from dataclasses import replace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from armbench.imu import ImuConfig,simulate_imu
from stage8_validation import calibration_fit
from boxing_reference import FILES,load,acquire
G=9.80665

def measure(a,w,c):
    z=simulate_imu(a,w,c)
    raw_a=z['accel_raw_mps2'];raw_w=z['gyro_raw_rads']
    clipped=np.any((z['accel_counts']==-32768)|(z['accel_counts']==32767)|(z['gyro_counts']==-32768)|(z['gyro_counts']==32767),axis=1)
    return raw_a,raw_w,clipped

def fit(c,seed):
    a=np.repeat(np.stack([s*G*np.eye(3)[i] for i in range(3) for s in (1,-1)]),1000,axis=0)
    ar,wr,rail=measure(a,np.zeros_like(a),replace(c,seed=seed))
    if rail.any(): raise ValueError('Calibration itself clips; reduce injected bias/scale')
    return calibration_fit(ar.reshape(6,1000,3),wr)

def evaluate(a,w,c,old,new,seed):
    ar,wr,rail=measure(a,w,replace(c,seed=seed))
    def errors(aa,ww):
        return {'accel_vector_rmse_mps2':float(np.sqrt(np.mean(np.sum((aa-a)**2,axis=1)))), 'gyro_vector_rmse_rad_s':float(np.sqrt(np.mean(np.sum((ww-w)**2,axis=1))))}
    ret={'rows':len(a),'rail_occupancy_percent':float(100*rail.mean()),'raw':errors(ar,wr)}
    for key,(b,k,bg) in [('old_calibration',old),('recalibrated',new)]: ret[key]=errors((ar-b)*k,wr-bg)
    return ret

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--accel-bias',nargs=3,type=float,default=[.6,-.4,.3]);p.add_argument('--accel-scale',nargs=3,type=float,default=[1.04,.97,1.02]);p.add_argument('--gyro-bias',nargs=3,type=float,default=[.08,-.06,.04]);p.add_argument('--data',type=Path,default=ROOT/'datasets/boxing/elite_imu');p.add_argument('--out',type=Path,default=ROOT/'results/boxing/calibration_challenge');p.add_argument('--static-only',action='store_true');args=p.parse_args()
    if not np.isfinite(args.accel_bias+args.accel_scale+args.gyro_bias).all() or min(args.accel_scale)<=0: p.error('Finite biases and positive scales required')
    base=ImuConfig(accel_range_g=16,gyro_range_dps=2000,accel_lsb_per_g=2048,gyro_lsb_per_dps=16.4)
    changed=replace(base,accel_bias_mps2=np.array(args.accel_bias),accel_scale=np.array(args.accel_scale),gyro_bias_rads=np.array(args.gyro_bias));old=fit(base,11);new=fit(changed,22)
    rng=np.random.default_rng(42);a=rng.normal(size=(24,3));a=G*a/np.linalg.norm(a,axis=1,keepdims=True);a=np.repeat(a,250,axis=0)
    stat=evaluate(a,np.zeros_like(a),changed,old,new,33); result={'scope':'Virtual sensor recalibration only. Six known stationary gravity vectors and zero angular rate for fit; independent random static vectors and noise for test. Boxing measurements are treated as replay input to additional simulated errors; existing sensor errors are not removed or known. Gyro scale not estimated. No real device accuracy claim.','injected':{'accel_bias_mps2':args.accel_bias,'accel_scale':args.accel_scale,'gyro_bias_rad_s':args.gyro_bias},'estimated':{'accel_bias_mps2':new[0].tolist(),'accel_scale':(1/new[1]).tolist(),'gyro_bias_rad_s':new[2].tolist()},'static':stat,'boxing':{}}
    if not args.static_only:
        for i,(name,md5) in enumerate(FILES.items()):
            path=args.data/name;acquire(path,md5,False);gyro,acc,layout=load(path)
            result['boxing'][name]=evaluate(acc*G,np.deg2rad(gyro),changed,old,new,100+i);result['boxing'][name]['layout']=layout
    args.out.mkdir(parents=True,exist_ok=True);(args.out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2,allow_nan=False))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    groups={'static':stat,**result['boxing']};labels=list(groups);x=np.arange(len(labels))
    for sensor,unit in [('accel','mps2'),('gyro','rad_s')]:
        fig,ax=plt.subplots(figsize=(11,4));key=f'{sensor}_vector_rmse_{unit}'
        for i,mode in enumerate(('raw','old_calibration','recalibrated')): ax.bar(x+(i-1)*.25,[g[mode][key] for g in groups.values()],.25,label=mode)
        ax.set_xticks(x,labels,rotation=25,ha='right');ax.set_ylabel('Vector RMSE ('+unit+')');ax.legend();fig.tight_layout();fig.savefig(args.out/f'{sensor}.png',dpi=130);plt.close(fig)
    print('Saved:',args.out)
if __name__=='__main__':main()
