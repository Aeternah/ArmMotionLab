#!/usr/bin/env python3
"""Check footprint availability and electrical pad numbering against draft pin map.
Does not replace package drawing review, ERC, or DRC."""
import argparse, csv, re
from pathlib import Path
from collections import defaultdict

HERE=Path(__file__).resolve().parent

def audit(root, bom, pins):
    errors=0
    for row in bom:
        ref, fp=row['reference'], row['footprint']
        if ':' not in fp:
            print(f'FAIL {ref}: no footprint'); errors+=1; continue
        lib, name=fp.split(':',1)
        path=root/(lib+'.pretty')/(name+'.kicad_mod')
        if not path.is_file():
            print(f'FAIL {ref}: {path} not found'); errors+=1; continue
        text=path.read_text(encoding='utf-8')
        # KiCad 7 pads may have quoted or unquoted names. Mechanical NPTH pads
        # are not electrical contacts; blank pads are excluded.
        pads={a or b for a,b,kind in re.findall(r'\(pad\s+(?:"([^"]*)"|([^\s()"]+))\s+(\S+)',text) if kind!='np_thru_hole' and (a or b)}
        expected=pins[ref]
        missing=expected-pads; extra=pads-expected
        if missing or extra:
            print(f'FAIL {ref} {fp}: missing {sorted(missing)}, extra {sorted(extra)}'); errors+=1
        else:
            print(f'OK   {ref:3} {fp}: {len(pads)} numbered electrical pads')
    print(f'Footprints checked: {len(bom)}; mismatches/missing: {errors}')
    return errors

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/usr/share/kicad/footprints'))
    a=p.parse_args()
    with (HERE/'bom_draft.csv').open(newline='') as f: bom=list(csv.DictReader(f))
    pins=defaultdict(set)
    with (HERE/'pin_connections.csv').open(newline='') as f:
        for row in csv.DictReader(f): pins[row['reference']].add(row['pin'])
    raise SystemExit(bool(audit(a.root,bom,pins)))

if __name__=='__main__': main()
