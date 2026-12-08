#!/usr/bin/env python3
"""Local camera capture; 2D and model-inferred 3D elbow flexion, no claimed reference."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np


def flexion(s, e, w):
    a, b = np.asarray(s)-e, np.asarray(w)-e
    den = np.linalg.norm(a)*np.linalg.norm(b)
    if not np.isfinite(den) or den < 1e-8:
        return float('nan')
    return float(180-np.degrees(np.arccos(np.clip(a@b/den,-1,1))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--model',type=Path,default=Path('models/pose_landmarker_lite.task'))
    p.add_argument('--out',type=Path,default=Path('results/camera/session1'))
    p.add_argument('--side',choices=['left','right'],default='right')
    p.add_argument('--visibility',type=float,default=.7)
    a=p.parse_args()
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    if not a.model.is_file(): p.error(f'Model not found: {a.model}')
    if not 0<=a.visibility<=1: p.error('visibility must be in [0,1]')
    a.out.mkdir(parents=True,exist_ok=False)
    ids=(11,13,15) if a.side=='left' else (12,14,16)
    opts=vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(a.model)),running_mode=vision.RunningMode.VIDEO,num_poses=1,min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,min_tracking_confidence=.5)
    cap=cv2.VideoCapture(a.camera)
    if not cap.isOpened(): raise RuntimeError('Cannot open camera')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    fields=['frame','time_s','valid','visibility_min','flexion_2d_deg','flexion_3d_deg','marker']+[f'{joint}_{coord}' for joint in ('shoulder','elbow','wrist') for coord in ('px','py','world_x','world_y','world_z')]
    rows=[]; start=time.monotonic_ns(); last_ms=-1
    try:
        with vision.PoseLandmarker.create_from_options(opts) as detector, (a.out/'samples.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
            while True:
                ok,frame=cap.read(); stamp=time.monotonic_ns()
                if not ok: print('Camera read failed'); break
                t=(stamp-start)/1e9; ms=max(last_ms+1,int(t*1000)); last_ms=ms
                h,w=frame.shape[:2]
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),ms)
                row=dict(frame=len(rows),time_s=t,valid=0,marker='')
                label='No reliable arm'
                if result.pose_landmarks and result.pose_world_landmarks:
                    lm=result.pose_landmarks[0]; world=result.pose_world_landmarks[0]
                    v=min(float(lm[i].visibility or 0) for i in ids)
                    row['visibility_min']=v
                    pts=np.array([[lm[i].x*w,lm[i].y*h] for i in ids]); xyz=np.array([[world[i].x,world[i].y,world[i].z] for i in ids])
                    for j,xy,q in zip(('shoulder','elbow','wrist'),pts,xyz):
                        row.update(zip([f'{j}_{k}' for k in ('px','py','world_x','world_y','world_z')], [*xy,*q]))
                    if v>=a.visibility and np.isfinite(pts).all() and np.isfinite(xyz).all() and np.all(pts>=0) and np.all(pts<[w,h]):
                        d2,d3=flexion(*pts),flexion(*xyz)
                        if np.isfinite([d2,d3]).all():
                            row.update(valid=1,flexion_2d_deg=d2,flexion_3d_deg=d3)
                            label=f'2D {d2:.1f} deg | 3D {d3:.1f} deg'
                            xy=[tuple(np.rint(q).astype(int)) for q in pts]
                            for u,vv in zip(xy,xy[1:]): cv2.line(frame,u,vv,(0,220,0),3)
                            for q in xy: cv2.circle(frame,q,6,(0,200,255),-1)
                cv2.putText(frame,label,(10,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
                cv2.putText(frame,'M: mark event | Q/Esc: finish',(10,60),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
                cv2.imshow('Arm Motion Lab - '+a.side,frame)
                key=cv2.waitKey(1)&255
                if key==ord('m'): row['marker']='manual_event'; print(f'Marker at {t:.3f}s')
                writer.writerow(row); rows.append(row)
                if len(rows)%30==0: f.flush()
                if key in (ord('q'),27): break
    finally:
        cap.release(); cv2.destroyAllWindows()
    if not rows: raise RuntimeError('No captured frames')
    valid=[r for r in rows if r['valid']]
    metrics={'frames':len(rows),'valid_frames':len(valid),'tracking_coverage_percent':100*len(valid)/len(rows),'effective_processed_fps':(len(rows)-1)/(rows[-1]['time_s']-rows[0]['time_s']) if len(rows)>1 else None,'side':a.side,'visibility_threshold':a.visibility,'timestamp':'host monotonic clock immediately after cap.read; not hardware exposure time','scope':'camera estimates only; no independent angle reference; coverage is NOT accuracy'}
    (a.out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=[r['time_s'] for r in rows]
    fig,ax=plt.subplots(figsize=(11,4));
    for key,label in [('flexion_2d_deg','Image plane'),('flexion_3d_deg','Estimated 3D')]: ax.plot(t,[r.get(key,np.nan) for r in rows],label=label)
    for r in rows:
        if r['marker']: ax.axvline(r['time_s'],color='gray',linestyle=':')
    ax.set(xlabel='Time (s)',ylabel='Elbow flexion (deg)',title='Camera estimates, not ground truth'); ax.legend(); fig.tight_layout(); fig.savefig(a.out/'angles.png',dpi=150); plt.close(fig)
    print(json.dumps(metrics,indent=2)); print('Saved:',a.out)

if __name__=='__main__': main()
