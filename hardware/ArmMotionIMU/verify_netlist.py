"""Compare native KiCad XML export with intended pin groups (including hierarchy)."""
import collections,csv,sys,xml.etree.ElementTree as ET
from pathlib import Path
expected=collections.defaultdict(set)
with (Path(__file__).parent/'pin_connections.csv').open() as f:
 for r in csv.DictReader(f):
  if r['net']!='NC' and not r['reference'].startswith('#'):
   expected[r['net']].add((r['reference'],r['pin']))
actual={};unknown=[];duplicates=[]
for net in ET.parse(sys.argv[1]).getroot().findall('./nets/net'):
 full=net.get('name','');leaf=full.rsplit('/',1)[-1]
 pins={(n.get('ref',''),n.get('pin','')) for n in net.findall('node') if not n.get('ref','').startswith('#')}
 if not pins:continue
 if leaf.startswith('unconnected-') and len(pins)==1 and not pins.intersection(set().union(*expected.values())):continue
 if leaf not in expected:unknown.append((full,sorted(pins)));continue
 if leaf in actual:duplicates.append(full)
 actual[leaf]=pins
bad=[]
for n in expected:
 if actual.get(n,set())!=expected[n]:bad.append((n,sorted(expected[n]-actual.get(n,set())),sorted(actual.get(n,set())-expected[n])))
for n,missing,extra in bad:print('MISMATCH',n,'missing:',missing,'extra:',extra)
for v in unknown:print('UNEXPECTED',v)
for v in duplicates:print('DUPLICATE NET',v)
print(f'Expected connected pins: {sum(map(len,expected.values()))}; net mismatches: {len(bad)}; unexpected nets: {len(unknown)}; duplicate net names: {len(duplicates)}')
sys.exit(bool(bad or unknown or duplicates))
