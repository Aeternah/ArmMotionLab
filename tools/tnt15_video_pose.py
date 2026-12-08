"""Offline multiview RGB pose extraction. No IMU inputs to pose estimation."""
import argparse, json, re, tempfile, zipfile
from pathlib import Path
import numpy as np
def project(P,x):
    y=P@np.r_[x,1.]
    return y[:2]/y[2] if y[2]>1e-8 else np.array([np.nan,np.nan])
def dlt(P,uv):
    A=np.stack([r for p,(u,v) in zip(P,uv) for r in (u*p[2]-p[0],v*p[2]-p[1])])
    _,_,V=np.linalg.svd(A)
    return V[-1,:3]/V[-1,3] if abs(V[-1,3])>1e-10 else np.full(3,np.nan)
def triangulate(P,uv,conf,threshold=12.):
    from itertools import combinations
    valid=np.flatnonzero(np.isfinite(uv).all(axis=1)&(conf>=.65))
    if len(valid)<2:return np.full(3,np.nan),0,np.nan
    best=None
    for i,j in combinations(valid,2):
        x=dlt(P[[i,j]],uv[[i,j]])
        e=np.array([np.linalg.norm(project(P[k],x)-uv[k]) for k in valid])
        use=valid[e<=threshold]
        if len(use)<2:continue
        score=(len(use),-float(np.mean(e[e<=threshold])))
        if best is None or score>best[0]:best=(score,use)
    if best is None:return np.full(3,np.nan),0,np.nan
    use=best[1]
    x=dlt(P[use],uv[use])
    e=np.array([np.linalg.norm(project(P[k],x)-uv[k]) for k in use])
    if not np.isfinite(e).all() or e.max()>threshold:return np.full(3,np.nan),0,np.nan
    return x,len(use),float(np.mean(e))
def parse_P(raw):
    s=raw.decode().split('P:',1)[1].split('K:',1)[0]
    P=np.loadtxt(s.strip().splitlines())[:3]
    # Projection matrices are defined up to sign. Two TNT15 matrices have negative determinant.
    return P * np.sign(np.linalg.det(P[:,:3]))
def main():
    import cv2, mediapipe as mp
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('--actor',default='mr',choices=['mr','pz','sg','sp'])
    p.add_argument('--scene',default='04',choices=['02','04'])
    p.add_argument('--model',type=Path,default=Path('models/pose_landmarker_full.task'))
    p.add_argument('--allow-tail-trim',action='store_true',help='Accept one-frame length difference ONLY if decoded timestamps align; assumes shared start and tail-only mismatch')
    p.add_argument('--out',type=Path,default=Path('results/tnt15/optical'))
    a=p.parse_args()
    if not a.model.is_file():raise SystemExit(f'Model not found: {a.model}')
    a.out.mkdir(parents=True,exist_ok=True)
    # shoulders, elbows, wrists, hips, indices, pinkies
    ids=[11,12,13,14,15,16,23,24,19,20,17,18]
    names=['lshoulder','rshoulder','lelbow','relbow','lwrist','rwrist','lhip','rhip','lindex','rindex','lpinky','rpinky']
    Ps=[]; UV=[]; C=[]; lengths=[]; fpss=[]; sizes=[]; timestamps=[]
    with zipfile.ZipFile(a.archive) as z,tempfile.TemporaryDirectory() as tmp:
        for cam in range(8):
            pattern=rf'(?:^|/)Images/{a.actor}/{a.scene}/TNT15_{a.actor}_{a.scene}_{cam:02d}\.mp4$'
            videos=[n for n in z.namelist() if re.search(pattern,n)]
            matrices=[n for n in z.namelist() if n.endswith(f'/proj{cam:02d}.txt') or n==f'proj{cam:02d}.txt']
            if len(videos)!=1 or len(matrices)!=1:raise ValueError((cam,videos,matrices))
            P=parse_P(z.read(matrices[0]))
            path=Path(tmp)/f'{cam}.mp4'
            path.write_bytes(z.read(videos[0]))
            cap=cv2.VideoCapture(str(path))
            fps=cap.get(cv2.CAP_PROP_FPS)
            if abs(fps-50)>0.1:raise ValueError(f'camera {cam} has fps {fps}, expected 50; frame sync needs audit')
            opts=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(a.model)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=1)
            uv=[]; conf=[]; pts=[]; size=None
            try:
                with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as detector:
                    while True:
                        ok,bgr=cap.read()
                        if not ok:break
                        pts.append(cap.get(cv2.CAP_PROP_POS_MSEC))
                        h,w=bgr.shape[:2]
                        if size is None:size=(w,h)
                        if (w,h)!=size or abs(w/h-800/600)>.01:raise ValueError('unexpected image geometry; calibration requires checking')
                        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                        res=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),len(uv)*20)
                        if res.pose_landmarks:
                            lm=res.pose_landmarks[0]
                            # Calibrated source pixel coordinates 800x600.
                            uv.append([[lm[i].x*800,lm[i].y*600] for i in ids])
                            conf.append([min(lm[i].visibility,lm[i].presence) for i in ids])
                        else:
                            uv.append(np.full((len(ids),2),np.nan));conf.append(np.zeros(len(ids)))
            finally:cap.release()
            if not uv:raise ValueError(f'empty camera {cam}')
            timestamps.append(np.asarray(pts));Ps.append(P);UV.append(np.asarray(uv));C.append(np.asarray(conf));lengths.append(len(uv));fpss.append(fps);sizes.append(size)
            print(f'Camera {cam}: {len(uv)} frames, {size}, {fps} fps',flush=True)
    common=min(lengths); trimmed=max(lengths)!=common
    if trimmed:
        if not a.allow_tail_trim or max(lengths)-common!=1:
            raise ValueError(f'Unequal lengths: {lengths}; use --allow-tail-trim only for a one-frame difference')
        expected=np.arange(common)*20.
        for cam,pts in enumerate(timestamps):
            if not np.isfinite(pts).all() or not np.allclose(pts[:common],expected,atol=2.,rtol=0):
                raise ValueError(f'Camera {cam}: decoded timestamps not aligned to 50 Hz from zero; manual sync audit needed')
        print(f'Using {common} common frames from {lengths}; assuming the extra frame is at the tail. PTS checks cannot exclude a missing source frame before encoding.')
    P=np.array(Ps); uv=np.stack([x[:common] for x in UV],axis=1); conf=np.stack([x[:common] for x in C],axis=1)
    xyz=np.full((common,len(ids),3),np.nan)
    counts=np.zeros(xyz.shape[:2],int); error=np.full(xyz.shape[:2],np.nan)
    for t in range(len(xyz)):
        for j in range(len(ids)):
            xyz[t,j],counts[t,j],error[t,j]=triangulate(P,uv[t,:,j],conf[t,:,j])
    key=f'{a.actor}_{a.scene}'
    np.savez_compressed(a.out/(key+'.npz'),xyz_world=xyz,joint_names=names,t=np.arange(len(xyz))/50,views_used=counts,reprojection_error_px=error,uv_calibration_px=uv,confidence=conf,projection=P)
    report={'scope':'Video-only triangulation; no IMU input. Reprojection error is not absolute 3D accuracy. Assumes videos preserve full uncropped calibrated image and frame correspondence.','actor':a.actor,'scene':a.scene,'frames':lengths,'common_frames':common,'tail_trim_assumption':trimmed,'decoded_pts_check':'50 Hz from zero, tolerance 2 ms' if trimmed else 'not required','fps':fpss,'sizes':sizes,'coverage_percent':dict(zip(names,(100*np.mean(counts>=2,axis=0)).tolist())),'median_reprojection_px':float(np.nanmedian(error)) if np.isfinite(error).any() else None}
    (a.out/(key+'.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
