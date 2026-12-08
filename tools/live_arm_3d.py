#!/usr/bin/env python3
"""Experimental 3D camera-driven arm; approximate shoulder frame, hinge elbow."""
import argparse, csv, json, sys,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from live_arm_tuned import sample_imu,lowpass
from stage8_validation import calibration_fit,measure
from dataclasses import replace


def unit(x):
    n=np.linalg.norm(x)
    if not np.isfinite(n) or n<1e-7: raise ValueError('Degenerate segment')
    return x/n


def target(points,previous=None):
    # +X image right, +Y optical depth, +Z up; fixed-camera assumption.
    p=np.asarray(points,float)@np.array([[1,0,0],[0,0,-1],[0,1,0]])
    u=unit(p[1]-p[0]); v=unit(p[2]-p[1]); theta=np.arccos(np.clip(u@v,-1,1))
    z=-u; bend=v-(u@v)*u
    if np.linalg.norm(bend)>.12:
        x=-unit(bend)
    else:
        # Near extension the bend plane is unobservable. Transport prior axis.
        basis=previous.as_matrix()[:,0] if previous is not None else np.eye(3)[np.argmin(abs(z))]
        proj=basis-(basis@z)*z
        if np.linalg.norm(proj)<1e-5:
            basis=np.eye(3)[np.argmin(abs(z))]; proj=basis-(basis@z)*z
        x=unit(proj)
    y=unit(np.cross(z,x)); x=np.cross(y,z)
    return Rotation.from_matrix(np.column_stack([x,y,z])),float(theta)


def wxyz(r): return np.roll(r.as_quat(),1)
def blend(a,b,weight): return a * Rotation.from_rotvec(weight * (a.inv()*b).as_rotvec())


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--side',choices=['left','right'],default='left'); p.add_argument('--camera',type=int,default=0); p.add_argument('--demo',action='store_true'); a=p.parse_args()
    import cv2,mujoco
    from armbench.imu import ImuConfig
    cfg=ImuConfig(accel_range_g=4,gyro_range_dps=500,accel_lsb_per_g=8192,gyro_lsb_per_dps=65.5); rng=np.random.default_rng(cfg.seed)
    poses=np.repeat(np.stack([s*9.80665*np.eye(3)[i] for i in range(3) for s in (1,-1)]),1000,axis=0); ar,gr,_,_=measure(poses,np.zeros_like(poses),replace(cfg,seed=101)); bias,gain,gb=calibration_fit(ar.reshape(6,1000,3),gr)
    m=mujoco.MjModel.from_xml_path(str(ROOT/'models/arm_3d.xml')); d=mujoco.MjData(m); dt=m.opt.timestep; stride=round(.01/dt)
    assert m.nq==5 and m.nv==4 and abs(stride*dt-.01)<1e-8
    cap=det=None
    if not a.demo:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        det=vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(ROOT/'models/pose_landmarker_full.task')),running_mode=vision.RunningMode.VIDEO,num_poses=1)); cap=cv2.VideoCapture(a.camera)
        if not cap.isOpened(): det.close(); cap.release(); raise RuntimeError('Cannot open camera')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    ids=(11,13,15) if a.side=='left' else (12,14,16); renderer=None; rows=[]; camera_rows=[]; frame_count=valid_count=ticks=0; target_r=filtered_r=None; target_e=filtered_e=0.; prev=None; debt=0.; start=time.monotonic(); last_ms=-1; prev_valid=False; af=gf=None; gaps=0
    out=ROOT/'results/live3d'/time.strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True,exist_ok=False)
    try:
        renderer=mujoco.Renderer(m,height=480,width=640)
        while True:
            if cap is not None:
                ok,frame=cap.read()
                if not ok: break
            else: frame=np.zeros((480,640,3),np.uint8)
            now=time.monotonic(); elapsed=now-start; delta=0 if prev is None else now-prev; prev=now
            if delta>.25: debt=0.; delta=0.; prev_valid=False; gaps+=1
            # Previous command, never apply a future camera frame to elapsed physics time.
            if filtered_r is not None:
                debt+=delta; n=int(debt/dt+1e-9); debt-=n*dt
                for _ in range(n):
                    if prev_valid:
                        filtered_r=blend(filtered_r,target_r,-np.expm1(-2*np.pi*4*dt)); filtered_e=lowpass(filtered_e,target_e,dt,4)
                    qgoal=d.qpos.copy(); qgoal[:4]=wxyz(filtered_r); qgoal[4]=filtered_e
                    err=np.zeros(m.nv); mujoco.mj_differentiatePos(m,err,1.,d.qpos,qgoal)
                    # Generalized torque in MuJoCo joint coordinates, limited to 40 Nm.
                    d.qfrc_applied[:3]=np.clip(65*err[:3]-8*d.qvel[:3]+d.qfrc_bias[:3],-40,40)
                    d.ctrl[0]=filtered_e; mujoco.mj_step(m,d); ticks+=1
                    if ticks%stride: continue
                    mujoco.mj_forward(m,d); acc=d.sensor('imu_accel').data.copy(); gyro=d.sensor('imu_gyro').data.copy(); raw_a,raw_g,sa,sg=sample_imu(acc,gyro,cfg,rng)
                    ca=(raw_a-bias)*gain; cg=raw_g-gb; af=ca if af is None else lowpass(af,ca,.01,5); gf=cg if gf is None else lowpass(gf,cg,.01,5)
                    mujoco.mj_differentiatePos(m,err,1.,d.qpos,qgoal)
                    rows.append([d.time,elapsed,int(prev_valid),np.degrees(filtered_e),np.degrees(d.qpos[4]),int(sa),int(sg),*acc,*gyro,*raw_a,*raw_g,*ca,*cg,*af,*gf, np.degrees(np.linalg.norm(err[:3]))])
            valid=False; raw_angle=np.nan
            if a.demo:
                new_r=Rotation.from_euler('xyz',[.45*np.sin(elapsed),.6*np.sin(.7*elapsed),.4*np.sin(.5*elapsed)]); new_e=.7+.55*np.sin(1.5*elapsed); valid=True
            else:
                ms=max(last_ms+1,int(elapsed*1000)); last_ms=ms
                r=det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),ms)
                if r.pose_landmarks and r.pose_world_landmarks:
                    l=r.pose_landmarks[0]; w=r.pose_world_landmarks[0]; h,ww=frame.shape[:2]; pts=np.array([[l[i].x*ww,l[i].y*h] for i in ids]); xyz=np.array([[w[i].x,w[i].y,w[i].z] for i in ids]); vis=min(float(l[i].visibility or 0) for i in ids)
                    if vis>=.7 and np.isfinite(pts).all() and np.isfinite(xyz).all() and np.all(pts>=0) and np.all(pts<[ww,h]):
                        try: new_r,new_e=target(xyz,target_r); valid=True
                        except ValueError: pass
                    if valid: cv2.polylines(frame,[np.rint(pts).astype(np.int32)],False,(50,240,100),3)
            if valid:
                raw_angle=np.degrees(new_e); target_r=new_r; target_e=float(np.clip(new_e,0,2.62))
                if filtered_r is None:
                    filtered_r=target_r; filtered_e=target_e; d.qpos[:4]=wxyz(filtered_r); d.qpos[4]=filtered_e; d.ctrl[0]=filtered_e; mujoco.mj_forward(m,d)
            camera_rows.append([elapsed,int(valid),raw_angle]); prev_valid=valid; frame_count+=1; valid_count+=int(valid)
            renderer.update_scene(d,camera='overview'); view=cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR); frame=cv2.resize(frame,(640,480)); canvas=np.hstack([frame,view]);
            cv2.putText(canvas,('DEMO' if a.demo else 'CAMERA')+(' TRACKING' if valid else ' HOLD'),(15,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(80,250,100) if valid else (40,80,250),2)
            cv2.putText(canvas,f'Input {raw_angle:.1f} | elbow {np.degrees(d.qpos[4]):.1f} deg',(655,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            if rows:
                rr=rows[-1]; cv2.putText(canvas,'Calibrated IMU: '+', '.join(f'{v:.2f}' for v in rr[19:22])+' m/s2',(655,455),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
            cv2.imshow('Arm Motion Lab | experimental 3D',canvas)
            if cv2.waitKey(16 if a.demo else 1)&255 in (ord('q'),27): break
    finally:
        if cap is not None: cap.release()
        if det is not None: det.close()
        if renderer is not None: renderer.close()
        cv2.destroyAllWindows()
        with (out/'simulation.csv').open('w',newline='') as f:
            wr=csv.writer(f); wr.writerow(['sim_time_s','host_time_s','eligible','command_deg','joint_deg','accel_saturated','gyro_saturated']+[f'{k}_{c}' for k in ['ideal_accel','ideal_gyro','raw_accel','raw_gyro','cal_accel','cal_gyro','filtered_accel','filtered_gyro'] for c in 'xyz']+['shoulder_error_deg']); wr.writerows(rows)
        with (out/'camera.csv').open('w',newline='') as f:
            wr=csv.writer(f); wr.writerow(['host_time_s','valid','flexion_3d_deg']); wr.writerows(camera_rows)
        x=np.asarray(rows,float); e=x[x[:,2]==1,4]-x[x[:,2]==1,3] if len(x) else np.array([])
        report={'scope':'Experimental 3D servo tracking, fixed shoulder position, approximate bend plane, no independent camera accuracy. Calibration is virtual only. No wrist rotation or anatomical shoulder limits.','demo':a.demo,'frames':frame_count,'coverage_percent':100*valid_count/max(frame_count,1),'samples':len(rows),'long_gaps':gaps,'shoulder_orientation_rmse_deg':float(np.sqrt(np.mean(x[x[:,2]==1,-1]**2))) if len(e) else None,'servo_rmse_deg':float(np.sqrt(np.mean(e**2))) if len(e) else None,'servo_within_5deg_percent':float(100*np.mean(abs(e)<=5)) if len(e) else None,'accel_saturation_percent':float(100*x[:,5].mean()) if len(x) else None,'gyro_saturation_percent':float(100*x[:,6].mean()) if len(x) else None,'accel_bias':bias.tolist(),'accel_gain':gain.tolist(),'gyro_bias':gb.tolist()}
        (out/'metrics.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); print('Saved:',out)
        if len(x):
            import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
            fig,ax=plt.subplots(3,1,figsize=(11,8),sharex=True)
            ax[0].plot(x[:,0],x[:,3],label='Filtered command'); ax[0].plot(x[:,0],x[:,4],label='Elbow'); ax[0].set_ylabel('deg'); ax[0].legend()
            for k,offset,label in [(1,19,'Calibrated acceleration (m/s²)'),(2,22,'Calibrated gyro (rad/s)')]:
                for j,c in enumerate('XYZ'): ax[k].plot(x[:,0],x[:,offset+j],label=c,lw=.8)
                ax[k].set_ylabel(label); ax[k].legend()
            for v in ax: v.grid(alpha=.2)
            ax[2].set_xlabel('Simulation time (s)'); fig.tight_layout(); fig.savefig(out/'signals.png',dpi=130); plt.close(fig)
if __name__=='__main__': main()
