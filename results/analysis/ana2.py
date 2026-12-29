"""Envelope comparison for the wider study: per circuit (pattern 1), JPEG at the coarser grid, and repeat-run spread."""
from front import *
import sys
def key(n): return 'spread' if n.startswith('td') else 'thermal' if n[:2]=='T_' else 'power' if n[0]=='P' else 'combined' if n[0]=='M' else None
def stall(d,th=.1):
    for f in sorted(glob.glob(d+'/*/results.json')):
        r=json.load(open(f));t=(r.get('trace') or [{'charge_overflow':0}])[-1]['charge_overflow']
        if t>th or r.get('gp',{}).get('iterations',0)>=1000: print('   check',f.split('/')[-2],'overflow',round(t,3),'iters',r['gp']['iterations'],'hpwl gp/final %.2f'%(r['gp']['hpwl']/r['hpwl']))
def groups(x):
    g={k:[] for k in('spread','thermal','power','combined')}
    for n,v in x.items():
        if key(n): g[key(n)].append(v)
    return g
L=(.02,.04,.06,.08,.1,.15)
if __name__=='__main__':
    for d in sys.argv[1:]:
        r=load(d)
        if 'base' in r: table(d,r['base'],groups(r),L);stall(d)
