from front import at
import json,glob,numpy as np,collections,sys
C={}
for f in glob.glob('cscore_*.json'): C.update(json.load(open(f)))
LV=(.03,.04,.05,.06,.08)
G={'spread':lambda n:n[:2]=='td','charge':lambda n:n[:2]=='M_','power':lambda n:n[0]=='P','thermal-ref':lambda n:n[:2]=='T_'}
def new(case,cs):
    o={'thermal':[],'local':[]};bad=0
    for f in glob.glob(f'cool/{case}/{cs}/*/results.json'):
        r=json.load(open(f))
        if r['gp']['hpwl']/r['hpwl']>1.1: bad+=1;continue
        o['thermal' if '/T_' in f else 'local'].append((r['hpwl'],r['peak_K_refined']))
    return o,bad
acc=collections.defaultdict(lambda:collections.defaultdict(dict))
for case in('reference','worn-tim','lidless','lidless-coolant'):
    for cs in sorted(C):
        x=C[cs][case];b=x['base'];g={k:[tuple(v) for n,v in x.items() if fn(n)] for k,fn in G.items()}
        if case!='reference':
            o,bad=new(case,cs)
            if len(o['thermal'])+len(o['local'])+bad<12: continue
            g.update(o)
        else: g['thermal']=g['thermal-ref']
        row={k:[at([tuple(b)]+v,b[0]*(1+l)) if v else np.nan for l in LV] for k,v in g.items()}
        for k,v in row.items(): acc[case][k][cs]=v
        acc[case]['base'][cs]=[b[1]]*len(LV)
for case,g in acc.items():
    cs=sorted(g['base']);print('\n==',case,cs)
    for k in('base','spread','charge','power','local','thermal-ref','thermal'):
        if k in g: print(f'{k:12s}',' | '.join(f'+{l*100:.0f}%: '+' '.join('%5.1f'%g[k][c][i] for c in cs) for i,l in enumerate(LV) if l in(.03,.04)))

print('\nmean over circuits (adaptec1 patterns averaged first)')
def per(g,k,i):
    d=collections.defaultdict(list)
    for c,v in g[k].items(): d[c.split('_')[0]].append(v[i])
    return np.array([np.mean(d[c]) for c in sorted(d)])
for case,g in acc.items():
    for i,l in enumerate(LV):
        n=[c for c in sorted(g['base'])]
        print(f'{case:16s} +{l*100:.0f}%',' '.join(f'{k} {per(g,k,i).mean():.1f}' for k in('base','spread','charge','power','local','thermal') if k in g),
              '| T-P',[round(float(g['thermal'][c][i]-g['power'][c][i]),1) for c in n],'T-L',[round(float(g['thermal'][c][i]-g['local'][c][i]),1) for c in n] if 'local' in g else '')
