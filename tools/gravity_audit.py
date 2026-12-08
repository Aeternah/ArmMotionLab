#!/usr/bin/env python3
"""Audit gravity axis using Stage 9 fit rotation/lag, without fitting to test data."""
import argparse, json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from optical_imu_validation import optical, predict, metric, G


def candidates(t, pos, quat, measured, rotation, fit_end):
    fit = (t >= 2) & (t < fit_end - 2)
    test = (t >= fit_end + 3) & (t < t[-1] - 2)
    predictions = {}
    for axis, name in enumerate('XYZ'):
        for sign in (-1, 1):
            gravity = np.zeros(3); gravity[axis] = sign * G
            key = ('-' if sign < 0 else '+') + name
            p, _ = predict(pos, quat, gravity)
            predictions[key] = p @ rotation.T
    common = np.isfinite(measured).all(axis=1)
    for p in predictions.values():
        common &= np.isfinite(p).all(axis=1)
    fit &= common; test &= common
    if min(fit.sum(), test.sum()) < 100:
        raise ValueError('Insufficient common fit/test samples')
    scores = {k: metric(p, measured, fit)['vector_rmse'] for k,p in predictions.items()}
    selected = min(scores, key=scores.get)
    return selected, scores, predictions, fit, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--stage9', type=Path, default=Path('results/stage9/optical_imu'))
    parser.add_argument('--out', type=Path, default=Path('results/stage10/gravity'))
    a = parser.parse_args()
    archives = list(Path('datasets/professional').glob('*.zip'))
    if a.archive is None and len(archives) != 1: raise ValueError('Specify --archive')
    report9 = json.loads((a.stage9/'metrics.json').read_text())
    data = pd.read_csv(a.stage9/'signals.csv')
    with ZipFile(a.archive or archives[0]) as z:
        t,pos,quat,info,name = optical(z,report9['take'],report9['side'])
    if name != report9['optical_file'] or len(t) != len(data) or not np.allclose(t,data['time_s'],rtol=0,atol=1e-8):
        raise ValueError('Stage 9 data and optical source do not match')
    measured = data[['real_acc_'+c for c in 'xyz']].to_numpy(float)
    rotation = np.asarray(report9['rotation_bone_to_sensor_matrix'])
    if rotation.shape != (3,3) or not np.allclose(rotation@rotation.T,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(rotation),1):
        raise ValueError('Invalid rotation')
    selected,scores,preds,fit,test = candidates(t,pos,quat,measured,rotation,report9['fit_end_s'])
    oldg = np.asarray(report9['gravity_world_mps2']); axis = np.argmax(abs(oldg)); old = ('+' if oldg[axis]>0 else '-')+'XYZ'[axis]
    prev = data[['pred_acc_'+c for c in 'xyz']].to_numpy(float)
    if not np.allclose(prev[test],preds[old][test],rtol=1e-6,atol=1e-6): raise ValueError('Original prediction mismatch; check source version')
    baseline = metric(preds[old], measured, test); updated = metric(preds[selected], measured, test)
    # Angle between force vectors: direction diagnostic, not joint angle accuracy.
    def direction(p):
        x,y=p[test],measured[test]; n=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1); good=n>1e-8
        angles=np.degrees(np.arccos(np.clip(np.sum(x[good]*y[good],axis=1)/n[good],-1,1)))
        return {'median_deg':float(np.median(angles)), 'p95_deg':float(np.percentile(angles,95))}
    out = {'scope':'Gravity-axis diagnostic using fixed Stage 9 gyro-derived mounting rotation and lag. Axis selected only on initial interval, tested on later interval of same previously examined recording; exploratory, not blind independent validation. No lever arm correction or bias fitting.', 'take':report9['take'],'sensor':report9['sensor_id'],'fit_end_s':report9['fit_end_s'],'fit_rows':int(fit.sum()),'test_rows':int(test.sum()),'old_gravity_axis':old,'selected_gravity_axis':selected,'fit_vector_rmse_by_gravity_axis_mps2':scores,'test_baseline':baseline,'test_selected':updated,'test_direction_baseline':direction(preds[old]),'test_direction_selected':direction(preds[selected]),'test_vector_rmse_reduction_percent':100*(1-updated['vector_rmse']/max(baseline['vector_rmse'],1e-12))}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'metrics.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(5,1,figsize=(13,11))
    ax[0].bar(list(scores),list(scores.values())); ax[0].set_ylabel('Fit RMSE (m/s²)'); ax[0].set_title('Gravity axis selection (fit only)')
    for j,c in enumerate('XYZ'):
        for label,x in [('Measured',measured),('Original',preds[old]),('Selected',preds[selected])]:
            ax[j+1].plot(t,np.where(test,x[:,j],np.nan),label=label,lw=.7)
        ax[j+1].set_ylabel(c+' (m/s²)'); ax[j+1].legend(loc='upper right',fontsize=8)
    for key,label in [(old,'Original'),(selected,'Selected')]:
        ax[4].plot(t,np.where(test,np.linalg.norm(preds[key]-measured,axis=1),np.nan),label=label,lw=.8)
    ax[4].set_ylabel('Vector error (m/s²)'); ax[4].set_xlabel('Optical time (s)'); ax[4].legend()
    for x in ax: x.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(a.out/'comparison.png',dpi=140); plt.close(fig)
    print(json.dumps(out,indent=2,allow_nan=False)); print('Saved:',a.out)

if __name__=='__main__': main()
