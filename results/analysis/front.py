"""Peak at equal wirelength: per design/pattern, method's Pareto front (linear interpolation; never extrapolated below its cheapest run)."""
import json,glob,os,re,sys,collections
import numpy as np
def load(d,filt=None):
    o={}
    for f in glob.glob(d+'/*/results.json'):
        r=json.load(open(f));o[f.split('/')[-2]]=(r['hpwl'],r.get('peak_K_refined') or np.nan)
    return o
def at(pts,h):
    """lowest peak reachable at wirelength <= h on the piecewise-linear lower envelope through the baseline"""
    p=sorted(pts);best=np.inf
    for i in range(len(p)):
        if p[i][0]<=h: best=min(best,p[i][1])
        for j in range(i+1,len(p)):
            if p[i][0]<=h<=p[j][0] and p[j][0]>p[i][0]:
                best=min(best,p[i][1]+(p[j][1]-p[i][1])*(h-p[i][0])/(p[j][0]-p[i][0]))
    return best
def table(name,base,groups,levels=(.02,.04,.06,.08,.1,.15)):
    print(f'\n{name}: baseline {base[0]:.4e} {base[1]:.2f} K'); out={}
    for g,p in groups.items():
        if not p: continue
        mx=max(x[0] for x in p)/base[0]-1
        out[g]=[at([base]+p,base[0]*(1+l)) if l<=mx+.01 else np.nan for l in levels]
        print(f'{g:10s}',' '.join(f'{x:6.2f}' for x in out[g]),f'  (max +{mx*100:.0f}%)')
    return out
