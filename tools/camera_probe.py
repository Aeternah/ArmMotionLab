#!/usr/bin/env python3
"""Measure delivery to OpenCV without MediaPipe or rendering (not sensor exposure FPS)."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera',type=int,default=10)
    p.add_argument('--seconds',type=float,default=8)
    a=p.parse_args()
    if a.seconds<2: p.error('Use at least 2 seconds')
    c=cv2.VideoCapture(a.camera,cv2.CAP_V4L2)
    try:
        if not c.isOpened(): raise RuntimeError('Cannot open camera; start phonecam and stop Arm Motion Lab capture first')
        reported=float(c.get(cv2.CAP_PROP_FPS))
        # Discard startup frames for one second.
        start=time.monotonic()
        while time.monotonic()-start<1:
            if not c.read()[0]: raise RuntimeError('Camera returned no frame')
        times=[]; duplicate=0; prev=None; size=None
        start=time.monotonic()
        while time.monotonic()-start<a.seconds:
            ok,frame=c.read(); now=time.monotonic()
            if not ok: raise RuntimeError('Camera stream interrupted')
            times.append(now); size=[frame.shape[1],frame.shape[0]]
            # Exact duplicates only: cannot establish unique sensor exposures.
            if prev is not None and np.array_equal(prev,frame): duplicate+=1
            prev=frame.copy()
        duration=time.monotonic()-start
        dt=np.diff(times)
        result={'camera':a.camera,'native_size':size,'driver_reported_fps':reported,'delivered_frames':len(times),'duration_s':duration,'delivered_fps':len(times)/duration,'median_frame_interval_ms':float(np.median(dt)*1000) if len(dt) else None,'p95_frame_interval_ms':float(np.percentile(dt,95)*1000) if len(dt) else None,'exact_adjacent_duplicate_frames':duplicate,'scope':'OpenCV read throughput including duplicate frames; not verified unique camera exposure rate or MediaPipe FPS.'}
        out=Path('results/camera/phone_probe.json');out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('Saved:',out)
    finally: c.release()

if __name__=='__main__': main()
