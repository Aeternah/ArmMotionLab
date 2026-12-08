#!/usr/bin/env python3
"""Prescribed optical kinematics in MuJoCo: two independent rigid forearms, ideal IMUs.
Not autonomous biomechanical dynamics. No reference IMU channels in the imposed motion.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from tnt15_benchmark import prepare,evaluate,smooth,unit,scores,FS
from tnt15_reference_audit import load_archive

GRAV=np.array([0.,0.,-9.81])

def to_zup(x):return x[..., [0,2,1]]*np.array([1,-1,1])

def frame_rotations(d):
    # Minimal rotation transport: axial spin is unobserved, deliberately not invented.
    x=d[0]; seed=np.eye(3)[np.argmin(abs(x))]; y=unit(seed-x*np.dot(seed,x)); R=np.stack([x,y,np.cross(x,y)],axis=1); mats=[R]
    for a,b in zip(d[:-1],d[1:]):
        c=np.cross(a,b); s=np.linalg.norm(c); dot=np.clip(a@b,-1,1)
        if s>1e-10: R=Rotation.from_rotvec(c/s*np.arctan2(s,dot)).as_matrix()@R
        elif dot<0: R=Rotation.from_rotvec(np.pi*R[:,1]).as_matrix()@R
        mats.append(R)
    return Rotation.from_matrix(mats)

def model_xml(lengths,fraction):
    bodies=[]; sensors=[]
    for side,L in zip('lr',lengths):
        bodies.append(f'<body name="{side}"><freejoint/><geom type="capsule" size="0.035" fromto="{-fraction*L} 0 0 {(1-fraction)*L} 0 0" mass="1" contype="0" conaffinity="0"/><site name="{side}_imu" size="0.012" pos="0 0 0"/></body>')
        sensors.extend([f'<accelerometer name="{side}_acc" site="{side}_imu"/>',f'<gyro name="{side}_gyro" site="{side}_imu"/>'])
    return '<mujoco model="TNT15 imposed motion"><option gravity="0 0 -9.81" timestep="0.02"/><worldbody>'+''.join(bodies)+'</worldbody><sensor>'+''.join(sensors)+'</sensor></mujoco>'

def apply_state(mj,m,d,q,v,a):
    d.qpos[:]=q;d.qvel[:]=v;d.qacc[:]=a;d.qfrc_applied[:]=0
    mj.mj_inverse(m,d);d.qfrc_applied[:]=d.qfrc_inverse.copy();mj.mj_forward(m,d)
    return float(np.max(np.abs(d.qacc-a)))

def sensor(mj,m,d,name):
    i=mj.mj_name2id(m,mj.mjtObj.mjOBJ_SENSOR,name); adr=m.sensor_adr[i]; return d.sensordata[adr:adr+3].copy()

def self_test(mj,m,d):
    q=m.qpos0.copy();v=np.zeros(m.nv);a=np.zeros(m.nv);a[0]=2.;a[6]=2.
    e=apply_state(mj,m,d,q,v,a)
    for s in 'lr':
        np.testing.assert_allclose(sensor(mj,m,d,s+'_acc'),[2,0,9.81],atol=1e-6)
        np.testing.assert_allclose(sensor(mj,m,d,s+'_gyro'),0,atol=1e-6)
    if e>1e-6:raise RuntimeError('Inverse/forward acceleration self-test failed')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--actor',choices=['mr','pz','sg','sp'],default='mr');p.add_argument('--optical',type=Path,default=Path('results/tnt15/optical'));p.add_argument('--config',type=Path,default=Path('results/tnt15/benchmark/frozen_config.json'));p.add_argument('--out',type=Path,default=Path('results/tnt15/mujoco'));args=p.parse_args()
    import mujoco as mj
    cfg=json.loads(args.config.read_text());key=args.actor+'_04';ref=load_archive(args.archive)[(args.actor,'04')];rec=prepare(args.optical/(key+'.npz'),ref);_,curves=evaluate(rec,cfg,True)
    n=len(curves['l'][0]);q=np.zeros((n,14));lengths=[];rots={}
    for j,(s,e,w,mask,ar,wr) in enumerate(rec):
        x=unit(to_zup(smooth(w,cfg['method'],cfg['param'])-smooth(e,cfg['method'],cfg['param']))); rot=frame_rotations(x);rots[s]=rot
        lengths.append(float(np.median(np.linalg.norm(w-e,axis=1))));q[:,7*j:7*j+3]=to_zup(curves[s][-1]);q[:,7*j+3:7*j+7]=rot.as_quat()[:,[3,0,1,2]]
    xml=model_xml(lengths,cfg['fraction']);m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m);self_test(mj,m,d)
    v=np.zeros((n,m.nv))
    for i in range(n):
        lo=max(0,i-1);hi=min(n-1,i+1);mj.mj_differentiatePos(m,v[i],(hi-lo)/FS,q[lo],q[hi])
    # Translation uses same centered derivative as the benchmark; rotation finite differences approximate twist-free local rate.
    for j in range(2):v[:,6*j:6*j+3]=np.gradient(q[:,7*j:7*j+3],1/FS,axis=0)
    a=np.gradient(v,1/FS,axis=0); out={s:np.zeros((n,6)) for s in 'lr'}; err=0.
    for i in range(n):
        err=max(err,apply_state(mj,m,d,q[i],v[i],a[i]))
        for s in 'lr':out[s][i]=np.r_[sensor(mj,m,d,s+'_acc'),sensor(mj,m,d,s+'_gyro')]
    if err>1e-5:raise RuntimeError(f'Prescribed acceleration not reproduced: {err}')
    report={'scope':__doc__,'self_test':'passed','sample_hz':FS,'qacc_inverse_forward_max_abs_error':err,'config':cfg,'records':{}}
    payload={'t':np.arange(n)/FS,'qpos':q}
    for s in 'lr':
        ap,wp,ar,wr,mask,wm,_=curves[s]; free=rots[s].apply(out[s][:,:3])+GRAV;free_norm=np.linalg.norm(free,axis=1);omega=np.linalg.norm((out[s][:-1,3:]+out[s][1:,3:])/2,axis=1)
        delta=float(np.max(abs(free_norm-ap)))
        if delta>1e-5:raise RuntimeError(f'{s}: MuJoCo acceleration differs from analytical derivative: {delta}')
        report['records'][s]={'acceleration':scores(free_norm,ar,mask),'angular_rate':scores(omega,wr,wm),'acceleration_norm_vs_analytic_max_error':delta,'note':'reference angular rate includes unobserved axial spin; local axes not calibrated to XSens'}
        payload.update({s+'_imu_local':out[s],s+'_free_world':free,s+'_reference_free_norm':ar,s+'_reference_omega_norm':wr,s+'_acc_mask':mask,s+'_omega_mask':wm})
    args.out.mkdir(parents=True,exist_ok=True);(args.out/(key+'.xml')).write_text(xml);np.savez_compressed(args.out/(key+'.npz'),**payload);(args.out/(key+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':main()
