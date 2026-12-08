#!/usr/bin/env python3
"""Camera -> causal command smoothing -> planar MuJoCo -> virtual IMU.
No independent angle reference. Never interpret servo tracking as camera accuracy.
"""
import argparse, csv, json, math, sys, time
from collections import deque
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
G=9.80665


def flexion(p):
    p=np.asarray(p,float)
    u,v=p[0]-p[1],p[2]-p[1]
    den=np.linalg.norm(u)*np.linalg.norm(v)
    if not np.isfinite(den) or den<1e-8: return float('nan')
    return float(180-np.degrees(np.arccos(np.clip(u@v/den,-1,1))))


def lowpass(old,new,dt,hz):
    if hz<=0: return new
    return old+(-np.expm1(-2*np.pi*hz*dt))*(new-old)


def adc(x,unit):
    counts=np.clip(np.rint(x/unit),-32768,32767).astype(np.int16)
    return counts.astype(float)*unit


def sample_imu(acc,gyr,cfg,rng):
    a=acc*cfg.accel_scale+cfg.accel_bias_mps2+rng.normal(0,cfg.accel_white_noise_std_mps2,3)
    g=gyr*cfg.gyro_scale+cfg.gyro_bias_rads+rng.normal(0,cfg.gyro_white_noise_std_rads,3)
    au=G/cfg.accel_lsb_per_g; gu=np.pi/180/cfg.gyro_lsb_per_dps
    return adc(a,au),adc(g,gu),int(np.any((a/au>32767)|(a/au< -32768))),int(np.any((g/gu>32767)|(g/gu< -32768)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--side',choices=['left','right'],default='left')
    p.add_argument('--model',type=Path,default=ROOT/'models/pose_landmarker_full.task')
    p.add_argument('--xml',type=Path,default=ROOT/'models/arm_2d_tuned.xml')
    p.add_argument('--out',type=Path,default=None)
    p.add_argument('--visibility',type=float,default=.7)
    p.add_argument('--cutoff',type=float,default=4.)
    p.add_argument('--signal-cutoff',type=float,default=5.)
    p.add_argument('--angle',choices=['2d','3d'],default='3d')
    a=p.parse_args()
    if not (0<=a.visibility<=1 and 0<=a.cutoff<=20 and 0<=a.signal_cutoff<=40): p.error('Invalid visibility or cutoff')
    import cv2, mujoco, mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from armbench.imu import ImuConfig
    cfg=ImuConfig(accel_range_g=4,gyro_range_dps=500,accel_lsb_per_g=8192,gyro_lsb_per_dps=65.5); rng=np.random.default_rng(cfg.seed)
    out=a.out or ROOT/'results/live'/time.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    model=mujoco.MjModel.from_xml_path(str(a.xml)); data=mujoco.MjData(model)
    dt=float(model.opt.timestep); stride=round(.01/dt)
    if stride<1 or not np.isclose(stride*dt,.01): raise ValueError('Physics step must divide 0.01s')
    eq=int(model.jnt_qposadr[model.joint('elbow').id]); sq=int(model.jnt_qposadr[model.joint('shoulder').id]); lo,hi=np.degrees(model.jnt_range[model.joint('elbow').id]); si=model.actuator('shoulder_servo').id; ei=model.actuator('elbow_servo').id
    data.ctrl[si]=0
    ids=(11,13,15) if a.side=='left' else (12,14,16)
    opts=vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(a.model)),running_mode=vision.RunningMode.VIDEO,num_poses=1,min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,min_tracking_confidence=.5)
    cap=cv2.VideoCapture(a.camera)
    if not cap.isOpened(): raise RuntimeError('Cannot open camera')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    hist=deque(maxlen=500); frame_rows=[]; sim_rows=[]; filtered=None; af=gf=None; last=None; last_ms=-1; prev_valid=False; prev_measured=None; acc_time=0.; ticks=0; gaps=0; start=time.monotonic(); paused=False
    def text(img,s,xy,color=(230,230,230),size=.54): cv2.putText(img,s,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    def chart(canvas,box,series,labels,limits):
        x,y,w,h=box; cv2.rectangle(canvas,(x,y),(x+w,y+h),(48,55,64),1)
        ymin,ymax=limits; colors=[(230,180,60),(90,220,110),(100,130,255)]
        for k,values in enumerate(series):
            v=np.asarray(values,float); xx=np.linspace(x+3,x+w-3,len(v)); yy=y+h-4-(np.clip(v,ymin,ymax)-ymin)/(ymax-ymin)*(h-8)
            if len(v)>1: cv2.polylines(canvas,[np.rint(np.c_[xx,yy]).astype(np.int32)],False,colors[k],1,cv2.LINE_AA)
            text(canvas,labels[k],(x+8+k*110,y+16),colors[k],.42)
    try:
        with vision.PoseLandmarker.create_from_options(opts) as det:
            while True:
                ok,frame=cap.read(); stamp=time.monotonic()
                if not ok: break
                elapsed=stamp-start; ms=max(last_ms+1,int(elapsed*1000)); last_ms=ms
                hh,ww=frame.shape[:2]; vis=0.; d2=d3=float('nan'); valid=False
                r=det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),ms)
                if r.pose_landmarks and r.pose_world_landmarks:
                    l=r.pose_landmarks[0]; q=r.pose_world_landmarks[0]
                    pts=np.array([[l[i].x*ww,l[i].y*hh] for i in ids]); xyz=np.array([[q[i].x,q[i].y,q[i].z] for i in ids]); vis=min(float(l[i].visibility or 0.) for i in ids)
                    valid=vis>=a.visibility and np.isfinite(pts).all() and np.isfinite(xyz).all() and np.all(pts>=0) and np.all(pts<[ww,hh])
                    if valid:
                        d2,d3=flexion(pts),flexion(xyz); valid=bool(np.isfinite([d2,d3]).all())
                    if valid:
                        pp=np.rint(pts).astype(int); cv2.polylines(frame,[pp],False,(70,240,110),3); [cv2.circle(frame,tuple(x),6,(0,220,255),-1) for x in pp]
                measured=d3 if a.angle=='3d' else d2
                delta=0. if last is None else stamp-last; last=stamp
                if delta>.25: gaps+=1; acc_time=0.; delta=0.; prev_valid=False
                if valid and filtered is None:
                    filtered=float(np.clip(measured,lo,hi)); data.qpos[eq]=np.radians(filtered); data.ctrl[ei]=np.radians(filtered); mujoco.mj_forward(model,data)
                    delta=0.
                if filtered is not None:
                    acc_time+=delta; n=int(acc_time/dt+1e-9); acc_time-=n*dt
                    for j in range(n):
                        # Zero-order hold of previous valid camera sample over elapsed interval; freeze command during occlusion.
                        if prev_valid and not paused: filtered=float(lowpass(filtered,float(np.clip(prev_measured,lo,hi)),dt,a.cutoff))
                        data.ctrl[ei]=np.radians(filtered); mujoco.mj_step(model,data); ticks+=1
                        if ticks%stride: continue
                        mujoco.mj_forward(model,data)
                        acc=data.sensor('imu_accel').data.copy(); gyr=data.sensor('imu_gyro').data.copy(); ar,gr,asat,gsat=sample_imu(acc,gyr,cfg,rng)
                        af=ar.copy() if af is None else lowpass(af,ar,.01,a.signal_cutoff); gf=gr.copy() if gf is None else lowpass(gf,gr,.01,a.signal_cutoff)
                        sim=float(np.degrees(data.qpos[eq])); eligible=int(valid and prev_valid and not paused)
                        sim_rows.append([float(data.time),elapsed,eligible,int(valid),int(paused),filtered,sim,float(np.degrees(data.qpos[sq])),asat,gsat,*acc,*gyr,*ar,*gr,*af,*gf]); hist.append((ar.copy(),gr.copy()))
                frame_rows.append([elapsed,int(valid),vis,d2,d3,filtered if filtered is not None else float('nan'),int(paused)])
                prev_valid=valid; prev_measured=measured
                # The right-hand drawing is a projection of actual MuJoCo body/site positions.
                canvas=np.full((720,1200,3),(20,25,32),np.uint8); scale=min(600/ww,400/hh); fw,fh=round(ww*scale),round(hh*scale); x0=15+(600-fw)//2; y0=45+(400-fh)//2; canvas[y0:y0+fh,x0:x0+fw]=cv2.resize(frame,(fw,fh))
                text(canvas,'ARM MOTION LAB | LIVE PLANAR PROTOTYPE',(15,29),size=.75)
                text(canvas,f'{a.side.upper()}  visibility {vis:.2f}  '+(f'2D {d2:.1f} | 3D {d3:.1f}' if valid else 'TRACKING LOST'),(24,68),(70,245,120) if valid else (60,100,255),.56)
                text(canvas,'MuJoCo physical state (side projection)',(645,70),size=.65)
                if filtered is not None:
                    s=data.body('upper_arm').xpos.copy(); e=data.body('forearm').xpos.copy(); w=data.site('wrist_imu').xpos.copy(); sc=450.; origin=np.array([915.,145.]); xy=[tuple(np.rint(origin+np.array([-(v[0]-s[0]),-(v[2]-s[2])])*sc).astype(int)) for v in (s,e,w)]
                    cv2.line(canvas,xy[0],xy[1],(230,170,70),18,cv2.LINE_AA); cv2.line(canvas,xy[1],xy[2],(70,160,240),16,cv2.LINE_AA)
                    for point in xy: cv2.circle(canvas,point,8,(220,220,220),-1)
                    cv2.circle(canvas,xy[2],10,(70,70,240),-1)
                    text(canvas,f'Command {filtered:.1f} deg | Joint {np.degrees(data.qpos[eq]):.1f} deg',(645,410))
                text(canvas,'HOLD' if (paused or not valid) else 'TRACKING',(645,440),(60,110,255) if (paused or not valid) else (70,245,120))
                text(canvas,'Virtual raw accelerometer (m/s^2)',(20,480)); text(canvas,'Virtual raw gyroscope (rad/s)',(625,480))
                if hist:
                    aa=np.array([x[0] for x in hist]); gg=np.array([x[1] for x in hist]); chart(canvas,(20,490,560,175),aa.T,['X','Y','Z'],(-4*G,4*G)); chart(canvas,(625,490,550,175),gg.T,['X','Y','Z'],(-np.deg2rad(500),np.deg2rad(500)))
                text(canvas,f'Q/Esc finish | Space hold/resume | angle {a.angle} | command LPF {a.cutoff:g} Hz',(20,700),size=.58)
                cv2.imshow('Arm Motion Lab LIVE',canvas); key=cv2.waitKey(1)&255
                if key in (ord('q'),27): break
                if key==32: paused=not paused
    finally:
        cap.release(); cv2.destroyAllWindows()
        with (out/'camera.csv').open('w',newline='') as f:
            wr=csv.writer(f); wr.writerow(['host_time_s','valid','visibility','flexion_2d_deg','flexion_3d_deg','command_deg','paused']); wr.writerows(frame_rows)
        with (out/'simulation.csv').open('w',newline='') as f:
            wr=csv.writer(f); wr.writerow(['sim_time_s','host_frame_time_s','eligible','camera_valid','paused','command_deg','joint_deg','shoulder_deg','accel_saturated','gyro_saturated']+[f'{k}_{axis}' for k in ['ideal_accel','ideal_gyro','raw_accel','raw_gyro','filtered_accel','filtered_gyro'] for axis in 'xyz']); wr.writerows(sim_rows)
        arr=np.asarray(sim_rows,float); eligible=arr[arr[:,2]==1] if len(arr) else np.empty((0,10)); err=eligible[:,6]-eligible[:,5]
        metrics={'scope':'Servo follows filtered camera command; no independent camera accuracy. Fixed shoulder. Previous camera sample drives elapsed interval (zero-order hold). Host frame timestamps are not exposure times; sim pauses over long gaps. Virtual errors illustrative.', 'frames':len(frame_rows),'valid_frames':sum(r[1] for r in frame_rows),'coverage_percent':100*sum(r[1] for r in frame_rows)/len(frame_rows) if frame_rows else None,'sim_samples':len(sim_rows),'eligible_servo_samples':len(err),'servo_rmse_vs_filtered_command_deg':float(np.sqrt(np.mean(err**2))) if len(err) else None,'servo_within_5deg_percent':float(100*np.mean(np.abs(err)<=5)) if len(err) else None,'accel_saturation_percent':float(100*np.mean(arr[:,8])) if len(arr) else None,'gyro_saturation_percent':float(100*np.mean(arr[:,9])) if len(arr) else None,'long_frame_gaps':gaps,'command_cutoff_hz':a.cutoff,'signal_cutoff_hz':a.signal_cutoff,'side':a.side,'angle':a.angle,'accel_range_g':cfg.accel_range_g,'gyro_range_dps':cfg.gyro_range_dps,'xml':str(a.xml)}
        (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2)); print('Saved:',out)

if __name__=='__main__': main()
