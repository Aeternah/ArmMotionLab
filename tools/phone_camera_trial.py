#!/usr/bin/env python3
"""One planar camera + phone experiment. Not a certified angle calibration."""
import argparse,csv,json,time,sys,math
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.signal import savgol_filter
ROOT=Path(__file__).resolve().parents[1]
G=9.80665
# Start recording on phone before camera. All times are camera-relative.
PHASES=[(0,5,'REST: straight down',0),(5,15,'SYNC: 3 distinct slow bends',None),(15,20,'REST: straight down',0),(20,26,'HOLD 0 deg',0),(26,32,'HOLD 45 deg',45),(32,38,'HOLD 90 deg',90),(38,44,'HOLD 0 deg',0),(44,58,'TEST: slow bends, shoulder fixed',None)]
def phase(t):
    return next((p for p in PHASES if p[0]<=t<p[1]),PHASES[-1])
def angle(p):
    u,v=p[1]-p[0],p[2]-p[1]; den=np.linalg.norm(u)*np.linalg.norm(v)
    return np.degrees(np.arccos(np.clip(u@v/den,-1,1))) if den>1e-8 else np.nan

def capture(a):
    import cv2,mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    out=a.out; out.mkdir(parents=True,exist_ok=False)
    cap=cv2.VideoCapture(a.camera); cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    if not cap.isOpened(): raise RuntimeError('Cannot open camera')
    ids=(11,13,15) if a.side=='left' else (12,14,16)
    opts=vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(ROOT/'models/pose_landmarker_full.task')),running_mode=vision.RunningMode.VIDEO,num_poses=1)
    rows=[]; start=None; ready=None; ms=-1; completed=False
    try:
        with vision.PoseLandmarker.create_from_options(opts) as det:
            while True:
                ok,frame=cap.read(); stamp=time.monotonic()
                if not ok:
                    print('Camera read failed; capture interrupted.',flush=True); break
                if ready is None:
                    ready=stamp
                    print(f'Camera ready. Start phyphox NOW. Auto-start in {a.countdown:g}s.' if a.countdown>0 else 'Camera ready. Press SPACE in camera window to start.',flush=True)
                if start is None and a.countdown>0 and stamp-ready>=a.countdown:
                    start=stamp
                    print('RECORDING STARTED: 58 seconds. Follow the on-screen prompts.',flush=True)
                t=0 if start is None else stamp-start
                if start is not None and t>=58: completed=True; break
                ms=max(ms+1,int(stamp*1000)); h,w=frame.shape[:2]; vis=0.; d2=d3=tilt=np.nan; pts=None
                r=det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),ms)
                if r.pose_landmarks and r.pose_world_landmarks:
                    l=r.pose_landmarks[0]; q=r.pose_world_landmarks[0]
                    pts=np.array([[l[i].x*w,l[i].y*h] for i in ids]); xyz=np.array([[q[i].x,q[i].y,q[i].z] for i in ids]); vis=min(float(l[i].visibility or 0) for i in ids)
                    if vis>=.7 and np.isfinite(pts).all() and np.isfinite(xyz).all() and (pts>=0).all() and (pts<[w,h]).all():
                        d2,d3=angle(pts),angle(xyz); u=pts[1]-pts[0]; tilt=np.degrees(np.arctan2(abs(u[0]),u[1])); cv2.polylines(frame,[np.rint(pts).astype('int32')],False,(60,240,100),3)
                if start is not None: rows.append([t,d2,d3,tilt,vis])
                p=phase(t); valid=np.isfinite(d2) and tilt<=15
                if start is None:
                    first_line=(f'START PHYPhOX NOW | AUTO START IN {max(0,math.ceil(a.countdown-(stamp-ready)))} s' if a.countdown>0 else 'SPACE: start trial | ESC: cancel')
                else:
                    first_line=f'REC {t:04.1f}/58s | {p[2]}'
                lines=[first_line,f'2D {d2:.1f} | 3D {d3:.1f} | upper arm tilt {tilt:.1f}', 'GOOD: stay side-on' if valid else 'Keep shoulder, elbow, wrist visible; arm vertical']
                cv2.rectangle(frame,(0,0),(w,min(h,82)),(20,20,20),-1)
                if start is not None:
                    cv2.rectangle(frame,(0,h-8),(int(w*min(t/58,1)),h-1),(40,220,90),-1)
                for i,s in enumerate(lines): cv2.putText(frame,s,(8,24+i*24),cv2.FONT_HERSHEY_SIMPLEX,.49,(70,240,110) if valid else (40,120,255),2,cv2.LINE_AA)
                cv2.imshow('Arm Motion Lab | phone trial',frame); k=cv2.waitKey(1)&255
                if k==27:
                    print('Capture cancelled by ESC.',flush=True); break
                if k==32 and start is None and a.countdown==0:
                    start=time.monotonic()
                    print('RECORDING STARTED: 58 seconds.',flush=True)
    finally:
        cap.release(); cv2.destroyAllWindows()
        with (out/'camera.csv').open('w',newline='') as f:
            wr=csv.writer(f); wr.writerow(['time_s','angle_2d','angle_3d','upper_arm_tilt','visibility']); wr.writerows(rows)
        (out/'capture.json').write_text(json.dumps({'side':a.side,'physical_guides_used':a.guided,'completed':completed,'countdown_s':a.countdown,'frames':len(rows),'timestamp':'host monotonic after camera read; no hardware exposure clock'},indent=2))
        print('Saved:',out,'frames:',len(rows),'completed:',completed)
        if completed and rows:
            print('DONE. Stop phyphox and export CSV ZIP.',flush=True)
        else:
            print('INCOMPLETE: do not analyze; use a new --out directory for a new attempt.',flush=True)

def interp(t,x,q,gap):
    t=np.asarray(t); x=np.asarray(x); q=np.asarray(q); scalar=x.ndim==1
    if scalar:x=x[:,None]
    y=np.column_stack([np.interp(q,t,v,left=np.nan,right=np.nan) for v in x.T]); i=np.searchsorted(t,q); j=np.clip(i,1,len(t)-1); exact=(abs(q-t[np.clip(i,0,len(t)-1)])<1e-9)|(abs(q-t[np.clip(i-1,0,len(t)-1)])<1e-9)
    y[((t[j]-t[j-1]>gap)&~exact)|(q<t[0])|(q>t[-1])]=np.nan
    return y[:,0] if scalar else y

def blocks(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False])); return [slice(i,j) for i,j in edges.reshape(-1,2)]
def smooth(x,dt,der=0):
    y=np.full_like(x,np.nan,dtype=float); valid=np.isfinite(x) if x.ndim==1 else np.isfinite(x).all(axis=1)
    for s in blocks(valid):
        if s.stop-s.start>=31: y[s]=savgol_filter(x[s],31,3,deriv=der,delta=dt,axis=0); y[s.start:s.start+15]=np.nan; y[s.stop-15:s.stop]=np.nan
    return y

def sync(t,cam_speed,gt,gn):
    # Use only the first 20 s for fitting, including observed motion even
    # if the participant reacted late to prompts. Reserve t>=20 for evaluation.
    fit=(t>=0)&(t<20)&np.isfinite(cam_speed); scores=[]
    if fit.sum()<100 or np.std(cam_speed[fit])<.15: raise ValueError('Not enough visible motion before test interval')
    # Search all offsets compatible with nearly full overlap, not a fixed 30 s limit.
    lo=gt[0]-t[0]-.5; hi=gt[-1]-t[-1]+.5
    if hi<lo: raise ValueError('Phone recording is shorter than camera recording')
    for lag in np.arange(lo,hi+.001,.02):
        p=interp(gt,gn,t[fit]+lag,.08); mask=np.isfinite(p)
        if mask.sum()<.9*fit.sum() or np.std(p[mask])<.1: continue
        scores.append((float(np.corrcoef(cam_speed[fit][mask],p[mask])[0,1]),float(lag)))
    if not scores: raise ValueError('No common sync interval: check phone recording start')
    score,lag=max(scores); other=max((s for s,l in scores if abs(l-lag)>1.),default=-1.)
    return lag,score,other

def metrics(x,y,mask,angle_metric=False):
    mask=mask&np.isfinite(x)&np.isfinite(y); e=x[mask]-y[mask]
    if not len(e): return {'rows':0}
    r={'rows':int(len(e)),'rmse':float(np.sqrt(np.mean(e**2))),'mae':float(np.mean(abs(e))),'correlation':float(np.corrcoef(x[mask],y[mask])[0,1]) if min(np.std(x[mask]),np.std(y[mask]))>1e-9 else None}
    if angle_metric:
        r['within_5deg_percent']=float(100*np.mean(abs(e)<=5))
        r['within_10deg_percent']=float(100*np.mean(abs(e)<=10))
    return r

def stationary_baseline(t, acc, gyro):
    """Use only protocol-defined straight-down rest before the test interval.

    Require a continuous 1.5 s of quiet, plausible gravity. A single spike
    cannot invalidate an otherwise good recording. Never search test poses.
    """
    speed=np.linalg.norm(gyro,axis=1); force=np.linalg.norm(acc,axis=1)
    quiet=np.isfinite(speed)&np.isfinite(force)&(speed<=.15)&(abs(force-G)<=.7)
    candidates=[]; details=[]
    for lo,hi,name in [(.5,4.5,'initial_rest'),(16.,19.,'second_rest')]:
        phase_mask=(t>=lo)&(t<hi); good=quiet&phase_mask
        idx=np.flatnonzero(phase_mask&np.isfinite(speed)); spans=[]
        for b in blocks(good):
            dur=float(t[b.stop-1]-t[b.start]+.02)
            spans.append(dur)
            if dur>=1.5-1e-8:
                # Ensure direction is stable too (slow motion can pass speed limit).
                av=acc[b]; ref=np.mean(av,axis=0); norm=np.linalg.norm(ref)
                if norm<1e-8: continue
                dev=np.degrees(np.arccos(np.clip((av@ref)/(np.linalg.norm(av,axis=1)*norm),-1,1)))
                spread=float(np.percentile(dev,95))
                if spread<=3.:
                    candidates.append((name,b,dur,spread))
        details.append({'phase':name,'window_s':[lo,hi],'finite_gyro_rows':int(len(idx)),
                        'quiet_rows':int(good.sum()),'longest_quiet_s':max(spans,default=0.),
                        'gyro_median_rad_s':float(np.median(speed[idx])) if len(idx) else None,
                        'gyro_max_rad_s':float(np.max(speed[idx])) if len(idx) else None})
    chosen=None; mask=np.zeros(len(t),dtype=bool)
    for name in ('initial_rest','second_rest'):
        pool=[x for x in candidates if x[0]==name]
        if pool:
            name,b,dur,spread=max(pool,key=lambda x:x[2]); mask[b]=True
            chosen={'phase':name,'window_s':[float(t[b.start]),float(t[b.stop-1]+.02)],
                    'rows':int(mask.sum()),'duration_s':dur,'direction_p95_deg':spread,
                    'mean_accel_mps2':np.mean(acc[b],axis=0).tolist()}
            break
    return mask, {'selection':chosen,'rest_windows':details,
                  'criteria':{'min_contiguous_s':1.5,'max_gyro_rad_s':.15,'max_abs_force_minus_g_mps2':.7,'max_direction_p95_deg':3.},
                  'scope':'Quiet IMU interval in protocol straight-down rest; absolute straightness is assumed, not independently measured.'}


def save_sync_diagnostics(out,t,x2,speed,acc,gyro,lag,corr,other,diagnostic):
    report={'lag_s':lag,'sync_fit_correlation':corr,'second_peak_outside_one_second':other,
            'sync_warning':bool(corr<.7 or corr-other<.05),
            'camera_finite_percent':float(100*np.mean(np.isfinite(x2))), **diagnostic}
    (out/'baseline_diagnostics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(3,1,figsize=(11,7),sharex=True)
    ax[0].plot(t,x2,label='Camera 2D (deg)'); ax[0].legend()
    ax[1].plot(t,speed,label='Camera angular speed'); ax[1].plot(t,np.linalg.norm(gyro,axis=1),label='Phone gyro norm'); ax[1].axhline(.15,color='gray',ls='--'); ax[1].set_ylabel('rad/s'); ax[1].legend()
    ax[2].plot(t,np.linalg.norm(acc,axis=1)); ax[2].axhspan(G-.7,G+.7,alpha=.12); ax[2].set_ylabel('m/s²'); ax[2].set_xlabel('Camera time (s)')
    for a in ax:
        for lo,hi in [(.5,4.5),(16,19)]: a.axvspan(lo,hi,color='gray',alpha=.15)
        if diagnostic['selection']:
            lo,hi=diagnostic['selection']['window_s']; a.axvspan(lo,hi,color='green',alpha=.2)
        a.grid(alpha=.2); a.set_xlim(0,20)
    fig.tight_layout(); fig.savefig(out/'baseline_diagnostics.png',dpi=130); plt.close(fig)
    print('Baseline diagnostics:',json.dumps(report,indent=2,allow_nan=False),flush=True)


def phone_angle(t,acc,gyro,axis,rest):
    # Gravity direction in sensor coordinates rotates opposite to body rotation.
    ref=np.mean(acc[rest],axis=0); ref-=axis*(ref@axis); ref/=np.linalg.norm(ref)
    proj=acc-(acc@axis)[:,None]*axis; mag=np.linalg.norm(proj,axis=1); good=(mag>G*.5)&np.isfinite(mag)
    grav=np.full(len(t),np.nan); grav[good]=-np.arctan2(np.cross(ref,proj[good])@axis,proj[good]@ref)
    w=gyro@axis; theta=np.full(len(t),np.nan); est=0.; last=None
    for i in range(len(t)):
        if not np.isfinite(w[i]) or not np.isfinite(acc[i]).all(): last=None; continue
        trust=np.isfinite(grav[i]) and abs(np.linalg.norm(acc[i])-G)<.5 and np.linalg.norm(gyro[i])<.2
        if last is None:
            if not trust: continue
            est=grav[i]
        else:
            dt=t[i]-t[last]; est+=.5*(w[i]+w[last])*dt
            if trust: est+=(-np.expm1(-dt/.5))*np.arctan2(np.sin(grav[i]-est),np.cos(grav[i]-est))
        theta[i]=est; last=i
    return np.degrees(theta),w

def replay(t,theta,r):
    import mujoco
    from live_arm_tuned import sample_imu,lowpass
    from armbench.imu import ImuConfig
    from stage8_validation import calibration_fit,measure
    from dataclasses import replace
    cfg=ImuConfig(accel_range_g=4,gyro_range_dps=500,accel_lsb_per_g=8192,gyro_lsb_per_dps=65.5); rng=np.random.default_rng(cfg.seed)
    poses=np.repeat(np.stack([s*G*np.eye(3)[i] for i in range(3) for s in (1,-1)]),1000,axis=0); ar,gr,_,_=measure(poses,np.zeros_like(poses),replace(cfg,seed=101)); bias,gain,gb=calibration_fit(ar.reshape(6,1000,3),gr)
    m=mujoco.MjModel.from_xml_path(str(ROOT/'models/arm_2d_tuned.xml')); m.site_pos[m.site('wrist_imu').id]=[0,0,-r]; dt=m.opt.timestep; assert np.isclose(.02/dt,round(.02/dt)); n=round(.02/dt)
    out=np.full((len(t),7),np.nan); saturation=[0,0,0]
    for s in blocks(np.isfinite(theta)):
        if s.stop-s.start<50: continue
        d=mujoco.MjData(m); cmd=float(np.clip(np.radians(theta[s.start]),-.01,2.4)); d.qpos[1]=cmd; d.ctrl[1]=cmd; mujoco.mj_forward(m,d); af=gf=None
        for i in range(s.start+1,s.stop):
            target=float(np.clip(np.radians(theta[i-1]),-.01,2.4))
            for _ in range(n):
                cmd=lowpass(cmd,target,dt,4); d.ctrl[1]=cmd; mujoco.mj_step(m,d)
            mujoco.mj_forward(m,d); aa=d.sensor('imu_accel').data.copy(); gg=d.sensor('imu_gyro').data.copy(); ra,rg,sa,sg=sample_imu(aa,gg,cfg,rng); ca=(ra-bias)*gain; cg=rg-gb; af=ca if af is None else lowpass(af,ca,.02,5); gf=cg if gf is None else lowpass(gf,cg,.02,5)
            # Output IMU at common 50 Hz, no claim of 100 Hz acquisition for this trial.
            if i>=s.start+25: out[i]=[np.degrees(d.qpos[1]),*af,*gf]; saturation[0]+=sa; saturation[1]+=sg; saturation[2]+=1
    return out,saturation

def analyze(a):
    from phone_calibration import load_stream
    source=a.out; meta=json.loads((source/'capture.json').read_text()); c=np.genfromtxt(source/'camera.csv',delimiter=',',names=True); out=source/'reanalysis'; out.mkdir(parents=True,exist_ok=True)
    if not meta.get('completed') or len(c)<50: raise ValueError('Incomplete camera recording: capture a complete trial in a new --out directory; then analyze that same directory.')
    with ZipFile(a.phone) as z: ac,_=load_stream(z,'Accelerometer'); gy,_=load_stream(z,'Gyroscope')
    cal=json.loads((ROOT/'results/phone_calibration/metrics.json').read_text()); ac[:,1:]=(ac[:,1:]-cal['accel_bias_mps2'])*cal['accel_gain']; gy[:,1:]-=cal['gyro_bias_rad_s']
    t=np.arange(0,min(58,c['time_s'][-1]),.02); valid=(c['visibility']>=.7)&(c['upper_arm_tilt']<=15)
    x2=interp(c['time_s'],np.where(valid,c['angle_2d'],np.nan),t,.20); x3=interp(c['time_s'],np.where(valid,c['angle_3d'],np.nan),t,.20); theta=smooth(x2,.02); speed=abs(np.radians(smooth(x2,.02,1)))
    gt=np.arange(gy[0,0],gy[-1,0],.02); gg=smooth(interp(gy[:,0],gy[:,1:],gt,.08),.02); lag,corr,other=sync(t,speed,gt,np.linalg.norm(gg,axis=1)); q=t+lag
    acc=smooth(interp(ac[:,0],ac[:,1:],q,.08),.02); gyro=smooth(interp(gy[:,0],gy[:,1:],q,.08),.02)
    rest,baseline=stationary_baseline(t,acc,gyro)
    save_sync_diagnostics(out,t,x2,speed,acc,gyro,lag,corr,other,baseline)
    if not rest.any():
        raise ValueError('No reliable straight-down quiet baseline in either pre-test rest window. See baseline_diagnostics.json/png; no accuracy metrics computed.')
    signed_speed=np.radians(smooth(x2,.02,1)); fit=(t>=0)&(t<20)&np.isfinite(signed_speed)&np.isfinite(gyro).all(axis=1)&(np.linalg.norm(gyro,axis=1)>.25)
    if fit.sum()<50: raise ValueError('Not enough phone rotation during sync')
    _,s,v=np.linalg.svd(gyro[fit],full_matrices=False); axis=v[0]
    if np.dot(signed_speed[fit],gyro[fit]@axis)<0:axis=-axis
    if corr<.7 or corr-other<.05 or s[0]**2/np.sum(s*s)<.85: raise ValueError('Unreliable synchronization or nonplanar rotation; diagnostics saved, no accuracy metrics.')
    if np.linalg.norm(np.mean(acc[rest],axis=0)-axis*(np.mean(acc[rest],axis=0)@axis))<G*.5: raise ValueError('Rotation axis near gravity: wrong motion plane')
    pa,w=phone_angle(t,acc,gyro,axis,rest); sim,sat=(np.full((len(t),7),np.nan),None) if a.no_sim else replay(t,theta,a.radius)
    test=t>=20; dyn=test&(np.linalg.norm(gyro,axis=1)>=.5); measured_a=np.linalg.norm(acc,axis=1); measured_g=np.linalg.norm(gyro,axis=1); predicted_a=np.linalg.norm(sim[:,1:4],axis=1); predicted_g=np.linalg.norm(sim[:,4:7],axis=1)
    report={'scope':'Exploratory reanalysis of previously examined trial; angle sign and time offset fit on first 20s; planar same-motion experiment; phone is a comparison IMU, not certified reference. Offline smoothing; no end-to-end live latency validation. Mount rotation not fitted; compare signal norms only. Camera drives MuJoCo, phone does not. Fixed shoulder and approximate phone center radius.', 'phone_time_equals_camera_time_plus_s':lag,'sync_fit_correlation':corr,'second_peak_outside_one_second':other,'sync_warning':bool(corr<.7 or corr-other<.05),'axis_phone':axis.tolist(),'axis_energy_fraction':float(s[0]**2/np.sum(s*s)), 'planarity_warning':bool(s[0]**2/np.sum(s*s)<.85),'radius_m':a.radius,'capture_completed':meta['completed'],'simulation_run':not a.no_sim,'sync_fit_interval_s':[0,20],'smoothing':'Savitzky-Golay order 3, 31 points at 50 Hz (offline)','test_speed_norm_correlation':metrics(speed,np.linalg.norm(gyro,axis=1),t>=20)['correlation'], 'camera_native_frames':len(c),'camera_native_fps':float(1/np.median(np.diff(c['time_s']))),'test_grid_rows':int(test.sum()),'camera_coverage_test_percent':float(100*np.mean(np.isfinite(x2[test]))),'phone_angle_vs_camera_2d_deg':metrics(x2,pa,test,True),'phone_angle_vs_camera_3d_deg':metrics(x3,pa,test,True),'sim_elbow_vs_phone_deg':metrics(sim[:,0],pa,test,True),'phone_angle_vs_camera_2d_dynamic_deg':metrics(x2,pa,dyn,True),'phone_angle_vs_camera_3d_dynamic_deg':metrics(x3,pa,dyn,True),'sim_accel_norm_all_mps2':metrics(predicted_a,measured_a,test),'sim_gyro_norm_all_rad_s':metrics(predicted_g,measured_g,test),'sim_accel_norm_dynamic_mps2':metrics(predicted_a,measured_a,dyn),'sim_gyro_norm_dynamic_rad_s':metrics(predicted_g,measured_g,dyn),'sim_saturation_counts_all_replay':sat,'static_guides':[]}
    if meta['physical_guides_used']:
        for lo,hi,label,ref in PHASES:
            if lo>=20 and ref is not None:
                mask=(t>=lo+2)&(t<hi-1); rref=np.full(len(t),ref,float); report['static_guides'].append({'phase':label,'approx_reference_deg':ref,'camera_2d':metrics(x2,rref,mask,True),'camera_3d':metrics(x3,rref,mask,True),'phone':metrics(pa,rref,mask,True)})
    # Native camera timestamps: interpolated phone estimate, no camera upsampling.
    native_phone=interp(t,pa,c['time_s'],.08); native_mask=valid&(c['time_s']>=20)
    report['native_camera_frame_comparison']={
        '2d':metrics(c['angle_2d'],native_phone,native_mask,True),
        '3d':metrics(c['angle_3d'],native_phone,native_mask,True)}
    report['baseline']=baseline
    report['test_reference']='Approximate physical guides if --guided; otherwise no independent angle reference.'
    np.savetxt(out/'comparison.csv',np.c_[t,x2,x3,pa,sim[:,0],measured_a,predicted_a,measured_g,predicted_g],delimiter=',',header='time_s,camera_2d,camera_3d,phone_angle,sim_elbow,phone_acc_norm,sim_acc_norm,phone_gyro_norm,sim_gyro_norm',comments='')
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)); print(json.dumps(report,indent=2,allow_nan=False))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(3,1,figsize=(12,8),sharex=True)
    for y,l in [(x2,'Camera 2D'),(x3,'Camera 3D'),(pa,'Phone IMU'),(sim[:,0],'MuJoCo')]:
        if np.isfinite(y).any(): ax[0].plot(t,y,label=l,lw=.9)
    ax[0].set_ylabel('Flexion (deg)'); ax[1].plot(t,measured_a,label='Phone'); ax[1].plot(t,predicted_a,label='MuJoCo calibrated + LPF') if not a.no_sim else None; ax[1].set_ylabel('Specific force norm (m/s²)'); ax[2].plot(t,measured_g,label='Phone'); ax[2].plot(t,speed if a.no_sim else predicted_g,label='Camera angular speed' if a.no_sim else 'MuJoCo calibrated + LPF'); ax[2].set_ylabel('Gyro norm (rad/s)'); ax[2].set_xlabel('Camera time (s)')
    for v in ax:v.axvspan(0,20,alpha=.12,color='gray',label='Fit / initial pose'); v.grid(alpha=.2); v.legend(loc='upper right')
    fig.suptitle('Exploratory reanalysis | phone vs camera'+(' (no MuJoCo)' if a.no_sim else ' and MuJoCo')); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=140); plt.close(fig); print('Saved:',out)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    c=sub.add_parser('capture'); c.add_argument('--out',type=Path,default=ROOT/'results/stage12/trial1'); c.add_argument('--side',choices=['left','right'],default='left'); c.add_argument('--camera',type=int,default=0); c.add_argument('--guided',action='store_true',help='Use actual physical angle guides, not guessed poses'); c.add_argument('--countdown',type=float,default=12,help='Auto-start seconds after first camera frame; 0 enables manual Space start')
    b=sub.add_parser('analyze'); b.add_argument('--out',type=Path,default=ROOT/'results/stage12/trial1'); b.add_argument('--phone',type=Path,default=ROOT/'datasets/phone/motion.zip'); b.add_argument('--radius',type=float,required=True,help='Elbow to approximate phone IMU center, meters'); b.add_argument('--no-sim',action='store_true',help='Only compare phone and camera, without MuJoCo')
    a=p.parse_args();
    if a.action=='capture':
        if not 0<=a.countdown<=25:p.error('Countdown must be 0–25 seconds')
        capture(a)
    else:
        if not .05<=a.radius<=.40:p.error('Radius must be 0.05–0.40 m')
        analyze(a)
if __name__=='__main__':main()
