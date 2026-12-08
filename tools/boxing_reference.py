#!/usr/bin/env python3
"""Audit published boxing IMU data; does not validate video or motion simulation."""
import argparse, csv, hashlib, json, os, urllib.request
from pathlib import Path
import numpy as np

RECORD='https://zenodo.org/records/14965635/files/'
FILES={
 'Lead_hook.csv':'9531479131a2c5b8da8a110f9777ba50',
 'Lead_jab.csv':'344ed2363b1a779295d898b45a0e15f1',
 'Lead_uppercut.csv':'58ea4db483fe2e8f61253f87dcc3fef2',
 'Rear_hook.csv':'7afeb98176754220908940a43621aab5',
 'Rear_jab.csv':'4fe8e5380c71368bfbdb874be6405db7',
 'Rear_uppercut.csv':'05494b0f403617681cd982d555922bcd',
}
COLS=('gyrx(deg/s)','gyry(deg/s)','gyrz(deg/s)','accx(g)','accy(g)','accz(g)')

def acquire(path, expected, download):
    if not path.exists():
        if not download: raise FileNotFoundError(f'{path}; use --download')
        tmp=path.with_suffix('.part')
        print('Downloading',path.name,flush=True)
        req=urllib.request.Request(RECORD+path.name+'?download=1',headers={'User-Agent':'ArmMotionLab educational research'})
        with urllib.request.urlopen(req,timeout=60) as response, tmp.open('wb') as out:
            while block:=response.read(65536): out.write(block)
        if hashlib.md5(tmp.read_bytes()).hexdigest()!=expected:
            tmp.unlink(); raise ValueError(f'Checksum failed: {path.name}')
        os.replace(tmp,path)
    if hashlib.md5(path.read_bytes()).hexdigest()!=expected:
        raise ValueError(f'Published checksum mismatch: {path}; move it aside and download again')

def load(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f)
        first=next(reader, None)
        if not first:
            raise ValueError(f'{path.name}: empty CSV')
        first=[v.strip() for v in first]
        if len(first)==6 and set(first)==set(COLS):
            order=[first.index(c) for c in COLS]
            rows=reader
            layout='explicit header'
        else:
            from itertools import chain
            try:
                if len(first)!=6: raise ValueError('expected six columns')
                values=[float(v) for v in first]
                if not np.isfinite(values).all(): raise ValueError('nonfinite')
            except ValueError as exc:
                raise ValueError(f'{path.name}: unsupported first row {first}') from exc
            order=list(range(6))
            rows=chain([first], reader)
            layout='headerless; gyro XYZ deg/s then accel XYZ g assumed from labeled files of same dataset'
        data=[]
        for row in rows:
            if not row or not any(v.strip() for v in row): continue
            if len(row)!=6: raise ValueError(f'{path.name}: expected six columns, got {len(row)}')
            data.append([float(row[i]) for i in order])
        a=np.array(data,dtype=float)
    if a.ndim!=2 or len(a)==0 or not np.isfinite(a).all():
        raise ValueError(f'{path.name}: empty/nonfinite data')
    return a[:,:3],a[:,3:],layout

def stats(x, limits):
    max_axis=np.max(np.abs(x),axis=1)
    norm=np.linalg.norm(x,axis=1)
    return {'axis_abs_max':np.max(np.abs(x),axis=0).tolist(),
            'max_axis_abs_p95':float(np.percentile(max_axis,95)),
            'max_axis_abs_p99':float(np.percentile(max_axis,99)),
            'norm_p99':float(np.percentile(norm,99)),
            'norm_max':float(norm.max()),
            'rows_exceeding_range_percent':{str(k):float(100*np.mean(max_axis>k)) for k in limits}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download',action='store_true');p.add_argument('--data',type=Path,default=Path('datasets/boxing/elite_imu'));p.add_argument('--out',type=Path,default=Path('results/boxing/reference'))
    args=p.parse_args();args.data.mkdir(parents=True,exist_ok=True);args.out.mkdir(parents=True,exist_ok=True)
    result={'doi':'10.5281/zenodo.14965635','nominal_hz':200,'scope':'Headerless files use the column order of labeled files as an explicit assumption. Published measured IMU only. Per-row exceedance of hypothetical ranges, not measured hardware saturation or simulated accuracy. No punch segmentation, participant split, or optical ground truth.','files':{}}
    print(f'{"Recording":20} {"Rows":>8} {"acc >4g":>10} {"acc >16g":>10} {"gyro >500":>11} {"gyro >2000":>12}')
    for name,md5 in FILES.items():
        path=args.data/name;acquire(path,md5,args.download);g,a,layout=load(path)
        s={'rows':len(a),'column_layout':layout,'accel_g':stats(a,[2,4,8,16]),'gyro_deg_s':stats(g,[250,500,1000,2000])};result['files'][name]=s
        ar=s['accel_g']['rows_exceeding_range_percent'];gr=s['gyro_deg_s']['rows_exceeding_range_percent']
        print(f'{name:20} {len(a):8d} {ar["4"]:9.2f}% {ar["16"]:9.2f}% {gr["500"]:10.2f}% {gr["2000"]:11.2f}%')
    target=args.out/'metrics.json';target.write_text(json.dumps(result,indent=2),encoding='utf-8');print('Saved:',target)
if __name__=='__main__': main()
