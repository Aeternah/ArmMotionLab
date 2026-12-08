#!/usr/bin/env python3
"""Experimental 3D camera-driven arm; approximate shoulder frame, hinge elbow."""
import argparse, base64, csv, json, sys,time
from pathlib import Path
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from live_arm_tuned import sample_imu,lowpass
from stage8_validation import calibration_fit,measure
from dataclasses import replace
from pose_stability import PointStabilizer, flexion_2d
from latest_camera import LatestCamera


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


def letterbox(frame,width,height,cv2):
    h,w=frame.shape[:2]; scale=min(width/w,height/h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    small=cv2.resize(frame,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    canvas=np.zeros((height,width,3),dtype=frame.dtype)
    x,y=(width-nw)//2,(height-nh)//2; canvas[y:y+nh,x:x+nw]=small
    return canvas


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--side',choices=['left','right'],default='left'); p.add_argument('--camera',type=int,default=10 if Path('/dev/video10').exists() else 0); p.add_argument('--demo',action='store_true'); p.add_argument('--ui-dir',type=Path,required=True); p.add_argument('--accel-range',type=int,choices=[2,4,8,16],default=4); p.add_argument('--gyro-range',type=int,choices=[250,500,1000,2000],default=500); p.add_argument('--mode',choices=['planar','spatial'],default='planar'); p.add_argument('--no-stabilize',action='store_true'); p.add_argument('--cutoff',type=float,default=4); p.add_argument('--signal-cutoff',type=float,default=5); p.add_argument('--pose-model',choices=['full','lite'],default='full'); p.add_argument('--inference-width',type=int,choices=[640,960,1280],default=960); p.add_argument('--preview-fps',type=int,choices=[10,15,20],default=15); p.add_argument('--delegate',choices=['cpu','gpu'],default='cpu'); p.add_argument('--imu-profile',type=Path); p.add_argument('--angle-offset-deg',type=float,default=0.); a=p.parse_args()
    if not (-30<=a.angle_offset_deg<=30):p.error('Invalid angle offset')
    if not (0<=a.cutoff<=20 and 0<=a.signal_cutoff<=40): p.error('Invalid cutoff')
    a.ui_dir.mkdir(parents=True,exist_ok=True)
    import cv2,mujoco
    from armbench.imu import ImuConfig
    cfg=ImuConfig(accel_range_g=a.accel_range,gyro_range_dps=a.gyro_range,accel_lsb_per_g=32768/a.accel_range,gyro_lsb_per_dps={250:131.,500:65.5,1000:32.8,2000:16.4}[a.gyro_range]); rng=np.random.default_rng(cfg.seed)
    poses=np.repeat(np.stack([s*9.80665*np.eye(3)[i] for i in range(3) for s in (1,-1)]),1000,axis=0); ar,gr,_,_=measure(poses,np.zeros_like(poses),replace(cfg,seed=101)); bias,gain,gb=calibration_fit(ar.reshape(6,1000,3),gr)
    if a.imu_profile is not None:
        from sensor_profile import load
        cfg,(bias,gain,gb)=load(a.imu_profile); rng=np.random.default_rng(cfg.seed)
        a.accel_range=cfg.accel_range_g; a.gyro_range=cfg.gyro_range_dps
    m=mujoco.MjModel.from_xml_path(str(ROOT/'models/arm_3d.xml')); d=mujoco.MjData(m); dt=m.opt.timestep; stride=round(.01/dt)
    assert m.nq==5 and m.nv==4 and abs(stride*dt-.01)<1e-8
    cap=det=capture=None
    if not a.demo:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        model_path=ROOT/f'models/pose_landmarker_{a.pose_model}.task'
        if not model_path.is_file(): raise FileNotFoundError(model_path)
        delegate=python.BaseOptions.Delegate.GPU if a.delegate=='gpu' else python.BaseOptions.Delegate.CPU
        det=vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(model_path),delegate=delegate),running_mode=vision.RunningMode.VIDEO,num_poses=1)); cap=cv2.VideoCapture(a.camera)
        if not cap.isOpened(): det.close(); cap.release(); raise RuntimeError(f'Cannot open camera {a.camera}. Start phonecam first or select camera 0.')
        # scrcpy owns the format of the loopback source; do not request 4:3.
        if a.camera != 10:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        print(f'Camera {a.camera}: reported {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}, {cap.get(cv2.CAP_PROP_FPS):.2f} FPS (driver metadata, not measured)',flush=True)
    ids=(11,13,15) if a.side=='left' else (12,14,16); renderer=None; rows=[]; camera_rows=[]; frame_count=valid_count=ticks=0; target_r=filtered_r=None; target_e=filtered_e=0.; prev=None; debt=0.; start=time.monotonic(); last_ms=-1; prev_valid=False; af=gf=None; gaps=0
    out=ROOT/'results/live3d'/time.strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True,exist_ok=False); published=0.; good_since=0
    if a.imu_profile is not None:(out/'imu_profile.json').write_text(a.imu_profile.read_text())
    image_filter=PointStabilizer(2.,fast_distance=12.); world_filter=PointStabilizer(.004,fast_distance=.025)
    recent_angles=deque(maxlen=256)
    last_pts=None; last_pts_time=-np.inf; native_size=None; elapsed=0.0; last_seq=0; skipped=0; ages=[]; infer_ms=[]; physics_ms=[]; render_ms=[]
    try:
        renderer=mujoco.Renderer(m,height=360,width=480)
        if cap is not None: capture=LatestCamera(cap).start()
        while not (a.ui_dir/'stop').exists():
            if cap is not None:
                packet=capture.next(last_seq)
                if packet is None: continue
                seq,captured_at,frame=packet
                skipped+=max(0,seq-last_seq-1); last_seq=seq
                ages.append((time.monotonic()-captured_at)*1000)
                native_size=[int(frame.shape[1]),int(frame.shape[0])]
            else: frame=np.zeros((360,480,3),np.uint8); captured_at=time.monotonic()
            now=time.monotonic(); elapsed=now-start; delta=0 if prev is None else now-prev; prev=now
            if delta>.25: debt=0.; delta=0.; prev_valid=False; gaps+=1
            # Previous command, never apply a future camera frame to elapsed physics time.
            physics_start=time.monotonic()
            if filtered_r is not None:
                debt+=delta; n=int(debt/dt+1e-9); debt-=n*dt
                for _ in range(n):
                    if prev_valid:
                        filtered_r=target_r if a.cutoff==0 else blend(filtered_r,target_r,-np.expm1(-2*np.pi*a.cutoff*dt)); filtered_e=lowpass(filtered_e,target_e,dt,a.cutoff)
                    qgoal=d.qpos.copy(); qgoal[:4]=wxyz(filtered_r); qgoal[4]=filtered_e
                    err=np.zeros(m.nv); mujoco.mj_differentiatePos(m,err,1.,d.qpos,qgoal)
                    # Generalized torque in MuJoCo joint coordinates, limited to 40 Nm.
                    d.qfrc_applied[:3]=np.clip(65*err[:3]-8*d.qvel[:3]+d.qfrc_bias[:3],-40,40)
                    d.ctrl[0]=filtered_e; mujoco.mj_step(m,d); ticks+=1
                    if ticks%stride: continue
                    mujoco.mj_forward(m,d); acc=d.sensor('imu_accel').data.copy(); gyro=d.sensor('imu_gyro').data.copy(); raw_a,raw_g,sa,sg=sample_imu(acc,gyro,cfg,rng)
                    ca=(raw_a-bias)*gain; cg=raw_g-gb; af=ca if af is None else lowpass(af,ca,.01,a.signal_cutoff); gf=cg if gf is None else lowpass(gf,cg,.01,a.signal_cutoff)
                    mujoco.mj_differentiatePos(m,err,1.,d.qpos,qgoal)
                    rows.append([d.time,elapsed,int(prev_valid),np.degrees(filtered_e),np.degrees(d.qpos[4]),int(sa),int(sg),*acc,*gyro,*raw_a,*raw_g,*ca,*cg,*af,*gf, np.degrees(np.linalg.norm(err[:3]))])
            physics_ms.append((time.monotonic()-physics_start)*1000)
            valid=False; raw_angle=np.nan; raw_2d=raw_3d=np.nan
            if a.demo:
                new_r=Rotation.identity() if a.mode=='planar' else Rotation.from_euler('xyz',[.45*np.sin(elapsed),.6*np.sin(.7*elapsed),.4*np.sin(.5*elapsed)]); new_e=.7+.55*np.sin(1.5*elapsed); valid=True
            else:
                ms=max(last_ms+1,int((captured_at-start)*1000)); last_ms=ms
                t_infer=time.monotonic(); input_frame=frame
                if frame.shape[1]>a.inference_width:
                    input_frame=cv2.resize(frame,(a.inference_width,round(frame.shape[0]*a.inference_width/frame.shape[1])),interpolation=cv2.INTER_AREA)
                r=det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(input_frame,cv2.COLOR_BGR2RGB)),ms)
                infer_ms.append((time.monotonic()-t_infer)*1000)
                if r.pose_landmarks and (a.mode=='planar' or r.pose_world_landmarks):
                    l=r.pose_landmarks[0]; h,ww=frame.shape[:2]; pts=np.array([[l[i].x*ww,l[i].y*h] for i in ids]); vis=min(float(l[i].visibility or 0) for i in ids)
                    xyz=None
                    if r.pose_world_landmarks:
                        w=r.pose_world_landmarks[0]; xyz=np.array([[w[i].x,w[i].y,w[i].z] for i in ids])
                    if vis>=.7 and np.isfinite(pts).all() and np.all(pts>=0) and np.all(pts<[ww,h]) and min(np.linalg.norm(np.diff(pts,axis=0),axis=1))>=12:
                        try:
                            raw_2d=np.degrees(flexion_2d(pts))
                            if xyz is not None and np.isfinite(xyz).all():
                                try: raw_3d=np.degrees(target(xyz,target_r)[1])
                                except ValueError: pass
                            shown=pts if a.no_stabilize else image_filter.update(pts,elapsed)
                            if a.mode=='planar':
                                new_r=Rotation.identity(); new_e=float(np.clip(flexion_2d(shown)+np.deg2rad(a.angle_offset_deg),0,np.pi))
                            elif xyz is not None and np.isfinite(xyz).all():
                                new_r,new_e=target(xyz if a.no_stabilize else world_filter.update(xyz,elapsed),target_r)
                            else: raise ValueError('No valid world landmarks')
                            valid=True; last_pts=shown.copy(); last_pts_time=elapsed
                        except ValueError: pass
                if valid:
                    pp=np.rint(last_pts).astype(np.int32); cv2.polylines(frame,[pp],False,(50,240,100),3)
                    for point in pp: cv2.circle(frame,tuple(point),4,(50,240,100),-1)
                elif last_pts is not None and elapsed-last_pts_time<=.30:
                    cv2.polylines(frame,[np.rint(last_pts).astype(np.int32)],False,(150,150,150),2)
            if valid:
                raw_angle=np.degrees(new_e); target_r=new_r; target_e=float(np.clip(new_e,0,2.62))
                if filtered_r is None:
                    filtered_r=target_r; filtered_e=target_e; d.qpos[:4]=wxyz(filtered_r); d.qpos[4]=filtered_e; d.ctrl[0]=filtered_e; mujoco.mj_forward(m,d)
            camera_rows.append([elapsed,int(valid),raw_3d,raw_2d,raw_angle]); prev_valid=valid; frame_count+=1; valid_count+=int(valid)
            if not a.demo:
                recent_angles.append([frame_count,float(captured_at),bool(valid),float(raw_2d) if np.isfinite(raw_2d) else None,float(raw_angle) if valid and np.isfinite(raw_angle) else None])
            if now-published>=1/a.preview_fps:
                t_render=time.monotonic()
                renderer.update_scene(d,camera='overview'); view=cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR); frame=letterbox(frame,480,360,cv2); canvas=np.hstack([frame,view])
                cv2.putText(canvas,('DEMO' if a.demo else 'CAMERA')+(' TRACKING' if valid else ' HOLD'),(15,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(80,250,100) if valid else (40,80,250),2)
                cv2.putText(canvas,f'{a.mode.upper()} | input {raw_angle:.1f} | elbow {np.degrees(d.qpos[4]):.1f} deg' if valid else f'{a.mode.upper()} | HOLD | elbow {np.degrees(d.qpos[4]):.1f} deg',(495,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
                if rows:
                    rr=rows[-1]; cv2.putText(canvas,'Calibrated IMU: '+', '.join(f'{v:.2f}' for v in rr[19:22])+' m/s2',(495,340),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
                ok,jpg=cv2.imencode('.jpg',canvas,[cv2.IMWRITE_JPEG_QUALITY,80])
                if ok:
                    recent=rows[-800:]
                    packet={'recent_angles':list(recent_angles),'jpeg':base64.b64encode(jpg.tobytes()).decode('ascii'),'rows':recent,'valid':bool(valid),'raw_angle':float(raw_angle) if np.isfinite(raw_angle) else None,'joint_deg':float(np.degrees(d.qpos[4])),'coverage':100*valid_count/max(frame_count,1),'frames':frame_count,'fps':frame_count/max(elapsed,.001),'elapsed':elapsed,'samples':len(rows),'capture_fps':capture.stats()[1] if capture else None,'skipped_capture_frames':skipped,'inference_ms':float(np.mean(infer_ms[-120:])) if infer_ms else None}
                    tmp=a.ui_dir/'preview.tmp'; tmp.write_text(json.dumps(packet,allow_nan=False)); tmp.replace(a.ui_dir/'preview.json'); published=now
                render_ms.append((time.monotonic()-t_render)*1000)
            if a.demo: time.sleep(.016)
    finally:
        if capture is not None: capture.close()
        elif cap is not None: cap.release()
        if det is not None: det.close()
        if renderer is not None: renderer.close()
        # No HighGUI window: Qt displays the preview in its own process.
        with (out/'simulation.csv').open('w',newline='') as f:
            wr=csv.writer(f); wr.writerow(['sim_time_s','host_time_s','eligible','command_deg','joint_deg','accel_saturated','gyro_saturated']+[f'{k}_{c}' for k in ['ideal_accel','ideal_gyro','raw_accel','raw_gyro','cal_accel','cal_gyro','filtered_accel','filtered_gyro'] for c in 'xyz']+['shoulder_error_deg']); wr.writerows(rows)
        with (out/'camera.csv').open('w',newline='') as f:
            wr=csv.writer(f); wr.writerow(['host_time_s','valid','flexion_3d_deg','flexion_2d_deg','stabilized_input_deg']); wr.writerows(camera_rows)
        x=np.asarray(rows,float); e=x[x[:,2]==1,4]-x[x[:,2]==1,3] if len(x) else np.array([])
        report={'scope':('Planar camera angle, fixed vertical shoulder; 3D physics/render, no independent camera accuracy.' if a.mode=='planar' else 'Experimental spatial tracking; fixed shoulder position, approximate bend plane, no independent camera accuracy.')+' Virtual calibration only. No wrist rotation or anatomical shoulder limits.','mode':a.mode,'camera_index':None if a.demo else a.camera,'camera_native_size':native_size,'processing_fps':frame_count/max(elapsed,.001),'landmark_stabilization':not a.no_stabilize,'demo':a.demo,'side':a.side,'accel_range_g':a.accel_range,'gyro_range_dps':a.gyro_range,'command_cutoff_hz':a.cutoff,'signal_cutoff_hz':a.signal_cutoff,'frames':frame_count,'coverage_percent':100*valid_count/max(frame_count,1),'samples':len(rows),'long_gaps':gaps,'shoulder_orientation_rmse_deg':float(np.sqrt(np.mean(x[x[:,2]==1,-1]**2))) if len(e) else None,'servo_rmse_deg':float(np.sqrt(np.mean(e**2))) if len(e) else None,'servo_within_5deg_percent':float(100*np.mean(abs(e)<=5)) if len(e) else None,'accel_saturation_percent':float(100*x[:,5].mean()) if len(x) else None,'gyro_saturation_percent':float(100*x[:,6].mean()) if len(x) else None,'accel_bias':bias.tolist(),'accel_gain':gain.tolist(),'gyro_bias':gb.tolist()}
        report.update({'imu_profile_used':a.imu_profile is not None,'angle_offset_deg':a.angle_offset_deg if a.mode=='planar' and not a.demo else 0.,'injected_accel_bias':cfg.accel_bias_mps2.tolist(),'injected_accel_scale':cfg.accel_scale.tolist(),'injected_gyro_bias':cfg.gyro_bias_rads.tolist(),'pose_model':a.pose_model,'delegate':a.delegate,'inference_width':a.inference_width,'preview_target_fps':a.preview_fps,'capture_delivered_fps':capture.stats()[1] if capture else None,'captured_frames':capture.stats()[0] if capture else None,'skipped_capture_frames':skipped,'unprocessed_at_shutdown':capture.stats()[0]-last_seq if capture else None,'timing_ms':{k:{'mean':float(np.mean(v)),'p95':float(np.percentile(v,95))} if v else None for k,v in [('capture_to_consumer',ages),('inference_including_resize',infer_ms),('physics_per_iteration',physics_ms),('preview_render_encode_write',render_ms)]}})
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
