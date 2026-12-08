#!/usr/bin/env python3
"""Capture once; compare Lite and Full on identical frames. Static geometric references only."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np

KEYS = {ord('0'): 0., ord('1'): 45., ord('2'): 90., ord('3'): 135.}


def flexion(points):
    s,e,w = np.asarray(points, dtype=float)
    u,v = s-e,w-e
    den = np.linalg.norm(u)*np.linalg.norm(v)
    if not np.isfinite(den) or den < 1e-8:
        return np.nan
    return float(180-np.degrees(np.arccos(np.clip(u@v/den,-1,1))))


def capture(out, camera):
    import cv2
    out.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(camera)
    writer = None
    rows = []
    reference = None
    start = time.monotonic()
    changed = start
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open camera')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        while True:
            ok, frame = cap.read()
            stamp = time.monotonic()
            if not ok: break
            if writer is None:
                h,w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out/'capture.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 30., (w,h))
                if not writer.isOpened(): raise RuntimeError('MJPG video writer unavailable')
            writer.write(frame)
            # Reference is accepted only after 1 second of settling; transition mode is unlabeled.
            label = reference if stamp-changed >= 1.0 else None
            rows.append((len(rows),stamp-start,label))
            display = frame.copy()
            text = 'MOVEMENT / no reference' if reference is None else f'Reference {reference:.0f} deg - hold still'
            cv2.putText(display,text,(10,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
            cv2.putText(display,'0=0  1=45  2=90  3=135  M=move  Q=finish',(10,60),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
            cv2.imshow('Capture - use physical angle guide', display)
            key=cv2.waitKey(1)&255
            if key in KEYS: reference=KEYS[key]; changed=time.monotonic()
            elif key==ord('m'): reference=None; changed=time.monotonic()
            elif key in (ord('q'),27): break
    finally:
        cap.release()
        if writer is not None: writer.release()
        cv2.destroyAllWindows()
        with (out/'frames.csv').open('w',newline='') as f:
            wr=csv.writer(f); wr.writerow(['frame','time_s','reference_deg']); wr.writerows(rows)
    if not rows: raise RuntimeError('No frames recorded')
    print('Saved',len(rows),'frames to',out)


def evaluate_model(out, model, side, threshold):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    meta=np.genfromtxt(out/'frames.csv',delimiter=',',names=True,ndmin=1)
    opts=vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.VIDEO,num_poses=1,min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,min_tracking_confidence=.5)
    ids=(11,13,15) if side=='left' else (12,14,16)
    cap=cv2.VideoCapture(str(out/'capture.avi'))
    if not cap.isOpened(): raise RuntimeError('Cannot read recording')
    values=[]; last_ms=-1; started=time.monotonic()
    try:
        with vision.PoseLandmarker.create_from_options(opts) as detector:
            for row in meta:
                ok,frame=cap.read()
                if not ok: raise RuntimeError('Video shorter than timestamps')
                ms=max(last_ms+1,int(row['time_s']*1000)); last_ms=ms
                h,w=frame.shape[:2]
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),ms)
                d2=d3=vis=np.nan
                if result.pose_landmarks and result.pose_world_landmarks:
                    lm=result.pose_landmarks[0]; world=result.pose_world_landmarks[0]
                    vis=min(float(lm[i].visibility or 0.) for i in ids)
                    pts=np.array([[lm[i].x*w,lm[i].y*h] for i in ids]); xyz=np.array([[world[i].x,world[i].y,world[i].z] for i in ids])
                    if vis>=threshold and np.isfinite(pts).all() and np.all(pts>=0) and np.all(pts<[w,h]):
                        d2,d3=flexion(pts),flexion(xyz)
                values.append([row['time_s'],row['reference_deg'],vis,d2,d3])
            if cap.read()[0]: raise RuntimeError('Video longer than timestamps')
    finally: cap.release()
    data=np.asarray(values)
    np.savetxt(out/(model.stem+'_angles.csv'),data,delimiter=',',header='time_s,reference_deg,visibility_min,flexion_2d_deg,flexion_3d_deg',comments='')
    return data, len(data)/max(time.monotonic()-started,1e-9)


def metrics(data, col):
    ref=data[:,1]; est=data[:,col]; valid=np.isfinite(est); labeled=np.isfinite(ref); m=valid&labeled
    n=int(labeled.sum()); k=int(m.sum()); err=est[m]-ref[m]
    result={'tracking_coverage_percent':float(100*valid.mean()),'labeled_frames':n,'valid_labeled_frames':k,'labeled_coverage_percent':100*k/n if n else None,'mae_deg':float(np.mean(abs(err))) if k else None,'rmse_deg':float(np.sqrt(np.mean(err**2))) if k else None,'within_5deg_of_valid_percent':float(100*np.mean(abs(err)<=5)) if k else None,'within_5deg_of_all_labeled_percent':float(100*np.sum(abs(err)<=5)/n) if n else None,'by_reference':{}}
    for r in sorted(set(ref[labeled])):
        selected=(ref==r); samples=est[selected&valid]
        result['by_reference'][str(int(r))]={'labeled':int(selected.sum()),'valid':len(samples),'mean_deg':float(samples.mean()) if len(samples) else None,'std_deg':float(samples.std()) if len(samples) else None}
    return result


def analyze(out, models, side, threshold):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report={'scope':'Static approximate physical angle guides, not certified calibration; no dynamic accuracy reference. Adjacent frames are correlated.','side':side,'visibility_threshold':threshold,'models':{}}
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for i,model in enumerate(models):
        if not model.is_file(): raise FileNotFoundError(model)
        data,fps=evaluate_model(out,model,side,threshold)
        report['models'][model.stem]={'offline_processing_fps':fps,'2d':metrics(data,3),'3d':metrics(data,4)}
        for ax,col in zip(axes,[3,4]):
            ax.plot(data[:,0],data[:,col],label=model.stem,alpha=.8)
            if i==0: ax.plot(data[:,0],data[:,1],'k--',label='Physical reference (static only)')
    for ax,label in zip(axes,['2D','3D']):
        ax.set_ylabel(label+' flexion (deg)'); ax.legend(); ax.grid(alpha=.25)
    axes[-1].set_xlabel('Capture time (s)'); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=140); plt.close(fig)
    (out/'quality.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['capture','analyze']); p.add_argument('--out',type=Path,default=Path('results/camera/quality1')); p.add_argument('--camera',type=int,default=0); p.add_argument('--side',choices=['left','right'],default='left'); p.add_argument('--visibility',type=float,default=.7); p.add_argument('--models',type=Path,nargs='+',default=[Path('models/pose_landmarker_lite.task'),Path('models/pose_landmarker_full.task')]); a=p.parse_args()
    if not 0<=a.visibility<=1: p.error('visibility must be between 0 and 1')
    if a.action=='capture': capture(a.out,a.camera)
    else: analyze(a.out,a.models,a.side,a.visibility)

if __name__=='__main__': main()
