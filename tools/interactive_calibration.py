"""Independent virtual six-position calibration and replay. No fitting to XSens."""
from pathlib import Path
from dataclasses import replace
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from armbench.imu import ImuConfig, simulate_imu
from armbench.reference import G
try:
    from .boxing_reference import FILES, load, acquire
except ImportError:
    from boxing_reference import FILES, load, acquire


def configuration(ab,asc,gb,an,gn,ag=16,gr=2000):
    return ImuConfig(accel_bias_mps2=np.array(ab),accel_scale=np.array(asc),gyro_bias_rads=np.array(gb),accel_white_noise_std_mps2=an,gyro_white_noise_std_rads=gn,accel_range_g=ag,gyro_range_dps=gr,accel_lsb_per_g={2:16384,4:8192,8:4096,16:2048}[ag],gyro_lsb_per_dps={250:131,500:65.5,1000:32.8,2000:16.4}[gr])


def measure(a,w,c,seed):
    r=simulate_imu(a,w,replace(c,seed=seed)); ar=r['accel_raw_mps2'];wr=r['gyro_raw_rads']
    rail=np.any((r['accel_counts']==-32768)|(r['accel_counts']==32767)|(r['gyro_counts']==-32768)|(r['gyro_counts']==32767),axis=1)
    return ar,wr,rail


def fit(c):
    a=np.repeat(np.stack([s*G*np.eye(3)[i] for i in range(3) for s in (1,-1)]),1000,axis=0)
    ar,wr,rail=measure(a,np.zeros_like(a),c,22)
    if rail.any():raise ValueError('Насыщение при калибровке: увеличь диапазон или уменьши смещение.')
    means=ar.reshape(6,1000,3).mean(axis=1);plus=means[[0,2,4],np.arange(3)];minus=means[[1,3,5],np.arange(3)]
    if np.any(plus-minus<G):raise ValueError('Недостаточная чувствительность для шестипозиционной калибровки.')
    return (plus+minus)/2,2*G/(plus-minus),wr.mean(axis=0)


def source_data(name,root=ROOT):
    if name=='static':
        rng=np.random.default_rng(42);a=rng.normal(size=(24,3));a=G*a/np.linalg.norm(a,axis=1,keepdims=True);a=np.repeat(a,250,axis=0)
        return a,np.zeros_like(a),'Независимые статические положения; синтетический эталон',None
    if name in FILES:
        p=root/'datasets/boxing/elite_imu'/name;acquire(p,FILES[name],False);w,a,layout=load(p)
        return a*G,np.deg2rad(w),'Реальный IMU как вход виртуальной электроники; '+layout,None
    if name.startswith('mujoco:'):
        _,actor,side=name.split(':');p=root/'results/tnt15/mujoco'/f'{actor}_04.npz'
        with np.load(p,allow_pickle=False) as d:
            y=d[side+'_imu_local'];t=d['t']
        return y[:,:3],y[:,3:],'Идеальный виртуальный IMU MuJoCo, локальные оси; не XSens',t
    raise ValueError(name)


def experiment(a,w,c,old,new):
    ar,wr,rail=measure(a,w,c,33)
    def correct(k):
        b,s,g=k;return (ar-b)*s,wr-g
    curves={'reference':(a,w),'raw':(ar,wr),'old':correct(old),'calibrated':correct(new)}
    metrics={}
    for key,(aa,ww) in curves.items():
        metrics[key]={'accel_rmse':float(np.sqrt(np.mean(np.sum((aa-a)**2,axis=1)))),'gyro_rmse':float(np.sqrt(np.mean(np.sum((ww-w)**2,axis=1))))}
    return curves,{'n':len(a),'rail_percent':float(100*rail.mean()),'metrics':metrics,'estimated':{'accel_bias':new[0].tolist(),'accel_scale':(1/new[1]).tolist(),'gyro_bias':new[2].tolist()}}
