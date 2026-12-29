from ana2 import *
td=json.load(open('td.json'))
def a1(s,x,M):
    g={k:[] for k in('spread','thermal','power','combined')};g['spread']=[(v[0],v[s+1]) for k,v in td.items() if k!='base']
    for n,v in M.items():
        if n.startswith('M_') and n.endswith(f'_s{s}'): g['combined'].append(v)
    for n,v in x.items():
        if f'_s{s}' in n and key(n) in('thermal','power'): g[key(n)].append(v)
    return (td['base'][0],td['base'][s+1]),g
if __name__=='__main__':
    x,M=load('a1n'),load('a1c');acc=collections.defaultdict(list)
    for s in range(1,5):
        b,g=a1(s,x,M)
        for k,v in table(f'adaptec1 p{s}',b,g,L).items(): acc[k].append(v)
    for k,v in acc.items(): print('MEAN',k,np.round(np.mean(v,0),2))
    stall('a1n')
