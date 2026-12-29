from ana3 import *
import csv
LV=(.02,.03,.04,.06,.08)
def bad(r): return r.get('gp') and r['gp']['hpwl']/r['hpwl']>1.1       # global placement diverged
def cases():
    x,M=load('a1n'),load('a1c')
    for s in range(1,5): yield (f'adaptec1 p{s}',)+a1(s,x,M)
    for d in('adaptec2n','adaptec3n','adaptec4n','bigblue1n','bigblue2n','j50_b256','j83_b256'):
        r=load(d)
        for f in glob.glob(d+'/*/results.json'):
            if bad(json.load(open(f))) : print('dropped',f); r.pop(f.split('/')[1])
        yield d,r['base'],groups(r)
if __name__=='__main__':
    T={}
    for n,b,g in cases():
        T[n]={}
        print(f'\n{n} base {b[1]:.1f}  max wl%',{k:round(100*(max(v)[0]/b[0]-1),1) for k,v in g.items() if v})
        for k,v in g.items():
            mx=max(v)[0]/b[0]-1;T[n][k]=[at([b]+v,b[0]*(1+l)) if l<=mx+.0025 else np.nan for l in LV];print(f'  {k:9s}',np.round(T[n][k],1))
    for i,l in enumerate(LV):
        A=[n for n in T if n[:4]=='adap' or n[:3]=='big'];C={}
        for n in A: C.setdefault(n.split()[0],[]).append(T[n])
        m={c:{k:np.mean([t[k][i] for t in v]) for k in v[0]} for c,v in C.items()}
        print(f'\n+{l*100:.0f}%', {k:np.round(np.mean([m[c][k] for c in m]),1) for k in('spread','power','thermal','combined')},'T-P by circuit',{c:round(m[c]['thermal']-m[c]['power'],2) for c in m})
