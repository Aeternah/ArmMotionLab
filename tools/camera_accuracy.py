"""Static, externally referenced camera-angle test; no MuJoCo as reference."""
from pathlib import Path
from statistics import median, fmean
from math import sqrt, isfinite
import json
from datetime import datetime

WINDOW_S = 2.0
GRACE_S = 0.6
MIN_FRAMES = 10
MIN_VALID_FRACTION = .8


def evaluate(reference, observations, interrupted=False):
    """One placement = one trial. Invalid/aborted trials count as misses."""
    if not isfinite(reference) or not 0 <= reference <= 150:
        raise ValueError('Reference flexion must be 0..150 degrees')
    frames = {int(row[0]): row for row in observations}
    valid = [r for r in frames.values() if r[2] and r[4] is not None and isfinite(r[4])]
    coverage = len(valid)/len(frames) if frames else 0.
    sufficient = (not interrupted and len(valid) >= MIN_FRAMES and coverage >= MIN_VALID_FRACTION)
    measured = median(r[4] for r in valid) if sufficient else None
    raw = [r[3] for r in valid if r[3] is not None and isfinite(r[3])]
    error = abs(measured-reference) if measured is not None else None
    return {'reference_deg':reference,'measured_deg':measured,
            'unprocessed_2d_median_deg':median(raw) if sufficient and raw else None,
            'absolute_error_deg':error,'processed_frames':len(frames),'valid_frames':len(valid),
            'tracking_coverage_percent':100*coverage,'valid_trial':sufficient,
            'interrupted':interrupted,'within_5deg':error is not None and error<=5,
            'within_10deg':error is not None and error<=10}


def summarize(trials):
    errors=[r['absolute_error_deg'] for r in trials if r['valid_trial']]
    n=len(trials)
    return {'attempts':n,'valid_attempts':len(errors),
            'rmse_valid_deg':sqrt(fmean(e*e for e in errors)) if errors else None,
            'mae_valid_deg':fmean(errors) if errors else None,
            'within_5deg_percent':100*sum(r['within_5deg'] for r in trials)/n if n else None,
            'within_10deg_percent':100*sum(r['within_10deg'] for r in trials)/n if n else None}


def save_report(path, settings, trials):
    report={'scope':'Static planar camera flexion versus user-entered external reference. Reference accuracy and placement are not verified by software. One placement = one trial; failed tracking trials count as misses; RMSE/MAE on valid trials only. Not dynamic or IMU accuracy.',
            'protocol':{'window_s':WINDOW_S,'min_valid_frames':MIN_FRAMES,'min_valid_fraction':MIN_VALID_FRACTION},
            'settings':settings,'saved_at':datetime.now().isoformat(timespec='seconds'),
            'summary':summarize(trials),'trials':trials}
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False));temp.replace(path)
    return report
