"""Independent structural connectivity check of generated KiCad hierarchy.
Not a native KiCad parser/ ERC. Supported subset: unrotated symbols, orthogonal wires,
local labels, hierarchical labels and root sheet pins. Checks complete net membership.
"""
import csv, json, re, collections
from pathlib import Path
D=Path(__file__).resolve().parent

def parse(s):
 stack=[];root=None
 for t in re.findall(r'"(?:\\.|[^"\\])*"|[^\s()]+|[()]',s):
  if t=='(':
   a=[]
   if stack:stack[-1].append(a)
   else:root=a
   stack.append(a)
  elif t==')':stack.pop()
  else:stack[-1].append(t)
 assert not stack
 return root

def ns(a,k):return [x for x in a if isinstance(x,list) and x[0]==k]
def one(a,k):return ns(a,k)[0]
def un(s):return json.loads(s) if s.startswith('"') else s
def prop(a,k):return next(un(p[2]) for p in ns(a,'property') if un(p[1])==k)
def pos(x):return tuple(round(float(y),5) for y in x[1:3])
class Graph:
 def __init__(self):self.parents={}
 def find(self,x):
  self.parents.setdefault(x,x)
  while x!=self.parents[x]:
   self.parents[x]=self.parents[self.parents[x]];x=self.parents[x]
  return x
 def join(self,a,b):self.parents[self.find(a)]=self.find(b)

def main():
 expected={(r['reference'],r['pin']):r['net'] for r in csv.DictReader((D/'pin_connections.csv').open())}
 bom={r['reference']:(r['value'],r['footprint']) for r in csv.DictReader((D/'bom_draft.csv').open())}
 root=parse((D/'ArmMotionIMU.kicad_sch').read_text()); files={'/':root};sheetports={};rootuuid=one(root,'uuid')[1]
 for sheet in ns(root,'sheet'):
  g=prop(sheet,'Sheetname'); child=parse((D/prop(sheet,'Sheetfile')).read_text()); files[g]=child
  pins={un(p[1]):(pos(one(p,'at')),p[2]) for p in ns(sheet,'pin')}; hp={un(p[1]):(pos(one(p,'at')),one(p,'shape')[1]) for p in ns(child,'hierarchical_label')};assert set(pins)==set(hp),g
  for n,(p,shape) in pins.items():assert shape==hp[n][1],(g,n);sheetports[g,n]=(p,hp[n][0])
  for s in ns(child,'symbol'):
   assert un(one(one(one(s,'instances'),'project'),'path')[1])=='/'+rootuuid+'/'+one(sheet,'uuid')[1]
 graph=Graph(); actual={}; allbom={};nc_marks=set(); labels_by_node=[]; wires_by_sheet={}
 for g,f in files.items():
  def pt(p):return (g,*p)
  points=set();wires=[]
  for w in ns(f,'wire'):
   a,b=map(pos,one(w,'pts')[1:]);assert a!=b and (a[0]==b[0] or a[1]==b[1]);points.update([a,b]);wires.append((a,b));graph.join(pt(a),pt(b))
  for l in ns(f,'label'):
   p=pos(one(l,'at'));n=un(l[1]);points.add(p);graph.join(pt(p),(g,'label',n));labels_by_node.append((pt(p),n))
  for l in ns(f,'hierarchical_label'):
   p=pos(one(l,'at'));points.add(p)
  for (child,n),(a,b) in sheetports.items():
   if g=='/':points.add(a)
  for m in ns(f,'no_connect'):nc_marks.add(pt(pos(one(m,'at'))))
  lib={un(x[1]):x for x in ns(one(f,'lib_symbols'),'symbol')}
  for s in ns(f,'symbol'):
   ref=prop(s,'Reference');x,y=pos(one(s,'at'));assert float(one(s,'at')[3])==0
   if not ref.startswith('#'):allbom[ref]=(prop(s,'Value'),prop(s,'Footprint'))
   for unit in ns(lib[un(one(s,'lib_id')[1])],'symbol'):
    for pin in ns(unit,'pin'):
     p=un(one(pin,'number')[1]);dx,dy=pos(one(pin,'at'));c=(round(x+dx,5),round(y-dy,5));key=(ref,p);assert key not in actual;actual[key]=(pt(c),pin[1]);points.add(c)
  # Include endpoints lying on the interior of a wire (T intersections).
  for a,b in wires:
   for c in points:
    if min(a[0],b[0])<=c[0]<=max(a[0],b[0]) and min(a[1],b[1])<=c[1]<=max(a[1],b[1]):graph.join(pt(a),pt(c))
  wires_by_sheet[g]=wires
 for (g,n),(a,b) in sheetports.items():graph.join(('/',*a),(g,*b))
 assert set(actual)==set(expected),(set(expected)-set(actual),set(actual)-set(expected))
 assert allbom==bom,(allbom,bom)
 bynode=collections.defaultdict(list); names=collections.defaultdict(set)
 for p,n in labels_by_node:names[graph.find(p)].add(n)
 for key,(p,pintype) in actual.items():
  n=expected[key];group=graph.find(p)
  if n=='NC':
   assert not names[group],(key,names[group]);assert p in nc_marks or pintype=='no_connect',(key,pintype)
  else:
   assert names[group]=={n},(key,n,names[group]);assert p not in nc_marks
  bynode[group].append((key,n))
 # Every intended connected net exactly one group; no shorted pins or duplicated net components.
 intended=collections.defaultdict(set)
 for k,n in expected.items():
  if n!='NC':intended[n].add(k)
 found={}
 for pins in bynode.values():
  nn={n for k,n in pins};assert len(nn)==1,pins;n=next(iter(nn))
  if n=='NC':assert len(pins)==1,pins;continue
  assert n not in found,n;found[n]={k for k,_ in pins}
 assert found==intended
 print(f'PASS: {len(files)} sheets, {len(allbom)} physical components, {len(sheetports)} hierarchy ports, {len(found)} nets, {sum(not r.startswith("#") for k in found.values() for r,p in k)} connected physical pins.')
 print('All component values and footprints unchanged; net membership and NC pins match CSV. Native KiCad/ERC still required.')
if __name__=='__main__':main()
