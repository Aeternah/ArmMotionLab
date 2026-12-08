"""Shared, persisted virtual IMU settings and explicitly fitted coefficients."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PROFILE=ROOT/'config'/'imu_profile.json'

def decode(payload):
    from armbench.imu import ImuConfig
    d=payload['settings']; k=payload['coefficients']
    ag=int(d['ag']); gr=int(d['gr'])
    def vector(v):
        x=np.asarray(v,dtype=float)
        if x.shape!=(3,) or not np.isfinite(x).all():raise ValueError('Некорректный вектор профиля')
        return x
    ab,asc,gb=map(vector,(d['ab'],d['asc'],d['gb']))
    b,g,w=map(vector,k)
    an,gn=float(d['an']),float(d['gn'])
    if np.any(asc<=0) or np.any(g<=0) or not np.isfinite([an,gn]).all() or min(an,gn)<0:raise ValueError('Некорректные параметры профиля')
    c=ImuConfig(accel_bias_mps2=ab,accel_scale=asc,gyro_bias_rads=gb,accel_white_noise_std_mps2=an,gyro_white_noise_std_rads=gn,accel_range_g=ag,gyro_range_dps=gr,accel_lsb_per_g={2:16384,4:8192,8:4096,16:2048}[ag],gyro_lsb_per_dps={250:131,500:65.5,1000:32.8,2000:16.4}[gr])
    return c,(b,g,w)

def load(path=PROFILE):
    return decode(json.loads(Path(path).read_text()))

def save(settings,coefficients,path=PROFILE):
    path=Path(path); payload={'settings':settings,'coefficients':[np.asarray(v).tolist() for v in coefficients]}; decode(payload)
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2,allow_nan=False));tmp.replace(path)
    return path
