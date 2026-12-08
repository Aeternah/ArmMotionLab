#!/usr/bin/env python3
"""Professional optical replay + magnitude benchmark. No IMU used to reconstruct poses.
Matplotlib replay, not rigid-body dynamics. Raw reference only for comparison.
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from tnt15_benchmark import prepare, evaluate, fill, smooth, FS
from tnt15_reference_audit import load_archive

EDGES=[('lshoulder','rshoulder'),('lshoulder','lhip'),('rshoulder','rhip'),('lhip','rhip'),('lshoulder','lelbow'),('lelbow','lwrist'),('rshoulder','relbow'),('relbow','rwrist'),('lwrist','lindex'),('lwrist','lpinky'),('rwrist','rindex'),('rwrist','rpinky')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('--actor',choices=['mr','pz','sg','sp'],default='mr')
    p.add_argument('--optical',type=Path,default=Path('results/tnt15/optical'))
    p.add_argument('--config',type=Path,default=Path('results/tnt15/benchmark/frozen_config.json'))
    p.add_argument('--out',type=Path,default=Path('results/tnt15/replay'));p.add_argument('--no-view',action='store_true')
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    key=args.actor+'_04'; path=args.optical/(key+'.npz'); cfg=json.loads(args.config.read_text())
    refs=load_archive(args.archive); rec=prepare(path,refs[(args.actor,'04')]); scores,curves=evaluate(rec,cfg,True)
    with np.load(path,allow_pickle=False) as d:
        raw=d['xyz_world'];names=list(d['joint_names'])
    n=len(curves['l'][0]);raw=raw[:n]; t=np.arange(n)/FS
    pose=np.stack([smooth(fill(raw[:,j])[0],cfg['method'],cfg['param']) for j in range(len(names))],axis=1)
    # Visualization only: map Y-up world to Z-up plotting coordinates; no scale fit.
    pose=pose[:,:,[0,2,1]]*np.array([1,-1,1]); raw=raw[:,:,[0,2,1]]*np.array([1,-1,1])
    import matplotlib
    if args.no_view:matplotlib.use('Agg')
    else:matplotlib.use('QtAgg')
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider,Button
    fig=plt.figure(figsize=(14,8)); gs=fig.add_gridspec(2,3,width_ratios=[1.25,1,1]); ax=fig.add_subplot(gs[:,0],projection='3d'); axes=[[fig.add_subplot(gs[i,j+1]) for j in range(2)] for i in range(2)]
    fig.subplots_adjust(left=.05,right=.97,bottom=.18,top=.89,wspace=.33,hspace=.32)
    fig.suptitle(f'TNT15 {key.upper()} | optical replay and XSens reference',fontsize=15)
    low=np.nanmin(raw.reshape(-1,3),axis=0);high=np.nanmax(raw.reshape(-1,3),axis=0);center=(low+high)/2; radius=max(.4,float(max(high-low)/2))*1.12
    ax.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),zlim=(center[2]-radius,center[2]+radius),xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)'); ax.set_box_aspect((1,1,1));ax.view_init(elev=15,azim=-65)
    links=[]
    for a,b in EDGES:
        color='#2563eb' if a.startswith('l') and b.startswith('l') else '#c2410c' if a.startswith('r') and b.startswith('r') else '#475569'
        line,=ax.plot([],[],[],lw=2.8,color=color);links.append((names.index(a),names.index(b),line))
    dots={s:ax.plot([],[],[],marker='s',markersize=7,linestyle='None',color='#0f766e',label='virtual IMU' if s=='l' else None)[0] for s in 'lr'};ax.legend(loc='upper left',fontsize=8)
    cursors=[]
    for col,s in enumerate('lr'):
        ap,wp,ar,wr,mask,wm,position=curves[s]
        for row,pred,ref,valid,unit in [(0,ap,ar,mask,'m/s²'),(1,wp,wr,wm,'rad/s')]:
            a=axes[row][col]; tt=(np.arange(len(pred))+(.5 if row else 0))/FS
            a.plot(tt,np.where(valid,ref,np.nan),lw=1.2,label='XSens');a.plot(tt,np.where(valid,pred,np.nan),lw=1.3,label='Optical estimate');a.set(xlabel='Time (s)',ylabel=unit,xlim=(0,t[-1]));a.grid(alpha=.22);a.legend(fontsize=8,loc='upper right'); st=scores[s]['angular_rate' if row else 'acceleration'];a.set_title(f'{"Left" if s=="l" else "Right"} | r={st["corr"]:.3f}, RMSE={st["rmse"]:.2f}');cursors.append(a.axvline(0,color='#334155',ls='--',lw=1))
    status=fig.text(.05,.07,'',fontsize=10)
    def draw(k):
        k=int(np.clip(k,0,n-1)); points=pose[k]
        for a,b,line in links:line.set_data_3d(*points[[a,b]].T)
        for s,dot in dots.items():
            pos=curves[s][-1][k][[0,2,1]]*np.array([1,-1,1]);dot.set_data_3d(*pos[:,None])
        for cur in cursors:cur.set_xdata([t[k],t[k]])
        ax.set_title(f'Frame {k+1}/{n} | {t[k]:.2f} s')
        status.set_text('Offline smoothing; interpolated pose for display. Gaps excluded from metrics. Gyro estimate excludes axial twist.')
        fig.canvas.draw_idle()
    draw(n//2)
    fig.savefig(args.out/(key+'_replay.png'),dpi=140)
    (args.out/(key+'_metrics.json')).write_text(json.dumps({'scope':__doc__,'config':cfg,'scores':scores},indent=2,allow_nan=False))
    print(f'Saved {args.out/(key+"_replay.png")}')
    if args.no_view:plt.close(fig);return
    slider=Slider(fig.add_axes([.16,.11,.58,.035]),'Frame',0,n-1,valinit=n//2,valstep=1);slider.on_changed(draw)
    button=Button(fig.add_axes([.78,.10,.12,.05]),'Play / Pause'); playing=[False]
    timer=fig.canvas.new_timer(interval=40)
    def tick():
        if playing[0]:slider.set_val((int(slider.val)+2)%n)
    def toggle(_):playing[0]=not playing[0]
    button.on_clicked(toggle);timer.add_callback(tick);timer.start();plt.show()
if __name__=='__main__':main()
