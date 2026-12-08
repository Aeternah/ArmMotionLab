#!/usr/bin/env python3
"""Inspect original TNT15 ZIP without unpacking or guessing quaternion order/units."""
import argparse,collections,json,re,zipfile
from pathlib import Path,PurePosixPath

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,default=Path('results/tnt15/inventory.json'));a=p.parse_args()
    result={'scope':'Archive inventory, not numerical validation. Scene 04 is dynamic punching; scene 02 rotating arms. Sensor format and projection matrix convention require verification before numerical comparison.','archive':a.archive.name,'files':0,'uncompressed_bytes':0,'scenes':{},'projection_samples':{},'text_previews':{}}
    with zipfile.ZipFile(a.archive) as z:
        items=[i for i in z.infolist() if not i.is_dir()];result['files']=len(items);result['uncompressed_bytes']=sum(i.file_size for i in items);result['extensions']=dict(collections.Counter(PurePosixPath(i.filename).suffix.lower() for i in items))
        for i in items:
            name=PurePosixPath(i.filename).name
            m=re.fullmatch(r'Sensor(Quat|Acc|FreeAcc)_(mr|pz|sg|sp)_(02|04)\.txt',name,re.I)
            v=re.fullmatch(r'TNT15_(mr|pz|sg|sp)_(02|04)_(\d+)\.mp4',name,re.I)
            proj=re.fullmatch(r'proj\d+\.txt',name,re.I)
            if m:
                kind,actor,scene=m.groups();key=f'{actor.lower()}_{scene}';rec=result['scenes'].setdefault(key,{'imu':{},'videos':[]});raw=z.read(i).decode('utf-8-sig',errors='replace');lines=[s for s in raw.splitlines() if s.strip()];rec['imu'][kind]={'path':i.filename,'nonempty_lines':len(lines),'first_lines':[s[:1800] for s in lines[:3]]}
            elif v:
                actor,scene,camera=v.groups();rec=result['scenes'].setdefault(f'{actor.lower()}_{scene}',{'imu':{},'videos':[]});rec['videos'].append({'camera':camera,'path':i.filename,'bytes':i.file_size})
            elif proj and len(result['projection_samples'])<8:
                result['projection_samples'][i.filename]=z.read(i).decode('utf-8-sig',errors='replace')[:4000]
            elif name.lower().endswith(('.txt','.csv')) and len(result['text_previews'])<8:
                with z.open(i) as f: result['text_previews'][i.filename]=f.read(1200).decode('utf-8-sig',errors='replace')
        result['sample_paths']=[i.filename for i in items[:50]]
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,ensure_ascii=False));print('Archive files:',result['files'],'uncompressed bytes:',result['uncompressed_bytes'])
    for key,val in sorted(result['scenes'].items()): print(key,'IMU:',{k:v['nonempty_lines'] for k,v in val['imu'].items()},'videos (RGB and/or silhouette):',len(val['videos']))
    print('Projection samples:',len(result['projection_samples']));print('Saved:',a.out)
if __name__=='__main__':main()
