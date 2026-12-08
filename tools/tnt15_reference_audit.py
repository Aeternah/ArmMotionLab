"""TNT15 reference audit. No fit to IMU, no video-model accuracy claim."""
import argparse, io, json, re, zipfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
SENSORS="lknee rknee belly lelbow relbow lhip rhip root lshoulder rshoulder".split()
G=np.array([0.,9.81,0.])
def load_archive(path):
    data={}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            m=re.search(r'Sensor(FreeAcc|Acc|Quat)_([a-z]+)_(02|04)\.txt$',name)
            if not m: continue
            kind, actor, scene=m.groups()
            raw=z.read(name).decode()
            lines=raw.splitlines()
            hdr=re.search(r'NumFrames:\s*(\d+)\s+NumSensors:\s*(\d+)',lines[0])
            assert hdr and int(hdr[2])==10,name
            assert next(x[1:].split() for x in lines if x.startswith('%lknee'))==SENSORS,name
            a=np.loadtxt(io.StringIO(raw),comments='%').reshape(-1,10,4 if kind=='Quat' else 3)
            assert len(a)==int(hdr[1]) and np.isfinite(a).all(),name
            d=data.setdefault((actor,scene),{})
            if kind in d: raise ValueError(f'Duplicate {actor} {scene} {kind}')
            d[kind]=a
    return data
def rms(x): return float(np.sqrt(np.mean(np.sum(x*x,axis=-1))))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,default=Path('results/tnt15/reference_audit'))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=load_archive(args.archive)
    result={'scope':'Reference consistency audit only; FreeAcc and Quat come from same IMU system; not independent simulation validation. FreeAcc mapping inferred from numeric records, not independently documented. Angular rate derived from adjacent quaternions at interval midpoint.','fps':50,'gravity_world_mps2':G.tolist(),'freeacc_world_mapping':'(x,z,-y)','records':{}}
    for (actor,scene),d in sorted(data.items()):
        a,f,q=[d[k] for k in ('Acc','FreeAcc','Quat')]
        if len(a)!=len(f) or len(a)!=len(q): raise ValueError('frame mismatch')
        r=Rotation.from_quat(q.reshape(-1,4)[:,[1,2,3,0]])
        fworld=f[:,:,[0,2,1]]*np.array([1,1,-1])
        grav=r.inv().apply(np.tile(G,(len(a)*10,1))).reshape(a.shape)
        closure=r.inv().apply((fworld+G).reshape(-1,3)).reshape(a.shape)
        w=(Rotation.from_quat(q[:-1].reshape(-1,4)[:,[1,2,3,0]]).inv()*Rotation.from_quat(q[1:].reshape(-1,4)[:,[1,2,3,0]])).as_rotvec().reshape(-1,10,3)*50
        key=f'{actor}_{scene}'
        idx=[3,4]
        result['records'][key]={'frames':len(a),'duration_samples_s':len(a)/50,'forearm_gravity_only_rmse_mps2':rms((a-grav)[:,idx]),'forearm_internal_closure_rmse_mps2':rms((a-closure)[:,idx]),'forearm_peak_freeacc_norm_mps2':float(np.max(np.linalg.norm(f[:,idx],axis=-1))),'forearm_peak_derived_omega_norm_dps':float(np.max(np.linalg.norm(w[:,idx],axis=-1))*180/np.pi),'quaternion_max_norm_error':float(np.max(np.abs(np.linalg.norm(q,axis=-1)-1)))}
        np.savez_compressed(args.out/(key+'.npz'),sensor_names=SENSORS,t=np.arange(len(a))/50,acc_local=a,freeacc_original=f,freeacc_world_candidate=fworld,quat_wxyz=q,omega_derived_local=w,omega_t=(np.arange(len(w))+.5)/50,gravity_only_local=grav,internal_closure_local=closure)
    (args.out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
