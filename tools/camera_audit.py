#!/usr/bin/env python3
"""Contact sheet from existing recording; no additional capture required."""
import argparse
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,default=Path('results/camera/quality1'))
    a=p.parse_args(); d=a.session
    meta=np.genfromtxt(d/'frames.csv',delimiter=',',names=True,ndmin=1)
    models={n:np.genfromtxt(d/f'pose_landmarker_{n}_angles.csv',delimiter=',',names=True,ndmin=1) for n in ('lite','full')}
    for n,x in models.items():
        if len(x)!=len(meta) or not np.allclose(x['time_s'],meta['time_s']): raise ValueError(f'{n}: timestamps do not match')
    groups=[]
    for angle in sorted(set(meta['reference_deg'][np.isfinite(meta['reference_deg'])])):
        idx=np.flatnonzero(meta['reference_deg']==angle)
        groups.append((str(int(angle)),idx[np.unique(np.linspace(0,len(idx)-1,min(4,len(idx))).round().astype(int))]))
    if not groups: raise ValueError('No labeled frames')
    fig,ax=plt.subplots(len(groups),4,figsize=(15,3.8*len(groups)),squeeze=False)
    cap=cv2.VideoCapture(str(d/'capture.avi'))
    if not cap.isOpened(): raise RuntimeError('Cannot open capture.avi')
    try:
        # Decode sequentially instead of relying on video seeking.
        targets={int(meta['frame'][idx]):(r,c,idx,label) for r,(label,inds) in enumerate(groups) for c,idx in enumerate(inds)}
        for axis in ax.flat: axis.axis('off')
        for frame_num in range(max(targets)+1):
            ok,frame=cap.read()
            if not ok: raise RuntimeError(f'Video ended at {frame_num}')
            if frame_num not in targets: continue
            r,c,i,label=targets[frame_num]; axis=ax[r,c]
            axis.imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            title=[f'Label {label}° | frame {frame_num} | {meta["time_s"][i]:.2f}s']
            for name,data in models.items():
                row=data[i]; title.append(f'{name}: 2D {row["flexion_2d_deg"]:.1f}° / 3D {row["flexion_3d_deg"]:.1f}° / vis {row["visibility_min"]:.2f}')
            axis.set_title('\n'.join(title),fontsize=8)
    finally: cap.release()
    fig.suptitle('Existing labeled frames — NaN means unavailable, labels are not certified reference')
    fig.tight_layout(); fig.savefig(d/'audit.png',dpi=150); plt.close(fig)
    print('Saved:',d/'audit.png')
if __name__=='__main__': main()
