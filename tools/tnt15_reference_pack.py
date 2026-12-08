#!/usr/bin/env python3
"""Pack original selected IMU and camera parameter files for format audit, not video."""
import argparse, json, re, zipfile
from pathlib import Path, PurePosixPath
ROOT=Path(__file__).resolve().parents[1]

def pack(archive,out):
    out.parent.mkdir(parents=True,exist_ok=True)
    selected=[]; videos=[]; found=set(); projections=[]
    with zipfile.ZipFile(archive) as src:
        for item in src.infolist():
            if item.is_dir(): continue
            n=PurePosixPath(item.filename).name
            m=re.fullmatch(r'Sensor(Quat|Acc|FreeAcc)_(mr|pz|sg|sp)_(02|04)\.txt',n,re.I)
            if m:
                key=tuple(s.lower() for s in m.groups())
                if key in found: raise ValueError(f'Duplicate IMU file: {item.filename}')
                found.add(key);selected.append(item)
            elif re.fullmatch(r'proj\d+\.txt',n,re.I): selected.append(item);projections.append(item.filename)
            elif re.fullmatch(r'TNT15_(mr|pz|sg|sp)_(02|04)_\d+\.mp4',n,re.I): videos.append({'path':item.filename,'bytes':item.file_size})
        if len(found)!=24 or len(projections)<8: raise ValueError(f'Expected 24 IMU files and >=8 projections; got {len(found)}, {len(projections)}')
        manifest={'source':archive.name,'scope':'Original IMU and camera matrices, no video content. Unmodified member bytes; no assumed quaternion ordering or acceleration coordinate convention. Video paths listed for next offline stage. Research use only.', 'files':[{'path':x.filename,'bytes':x.file_size,'crc32':f'{x.CRC:08x}'} for x in selected],'videos':videos}
        tmp=out.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as dst:
            for i,item in enumerate(selected):
                # Preserve source path inside manifest; use safe unique paths in new zip.
                name=f'original/{i:03d}_{PurePosixPath(item.filename).name}';manifest['files'][i]['packed_path']=name;dst.writestr(name,src.read(item))
            dst.writestr('manifest.json',json.dumps(manifest,indent=2))
        tmp.replace(out)
    print(f'IMU files: {len(found)}; projection files: {len(projections)}; video paths: {len(videos)}');print(f'Saved: {out} ({out.stat().st_size/1024/1024:.2f} MiB)')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,default=ROOT/'results/tnt15/reference_pack.zip');a=p.parse_args();pack(a.archive,a.out)
if __name__=='__main__':main()
