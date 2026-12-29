from final import *
LV6=(.03,.04,.05,.06,.08);acc=collections.defaultdict(lambda:collections.defaultdict(list))
for n,b,g in cases():
    c=n.split()[0].replace('_b256','')
    if c=='j83': continue
    for k,v in {'base':[b],**g}.items(): acc[c][k].append([at([b]+v,b[0]*(1+l)) for l in LV6])
G={c:{k:np.mean(v,0) for k,v in g.items()} for c,g in acc.items()}
for i,l in enumerate(LV6):
    print(f'\n+{l*100:.0f}%')
    for c in G: print(f'  {c:10s}',' '.join(f'{k} {G[c][k][i]:.1f}' for k in('base','spread','combined','power','thermal')))
    I=[c for c in G if c[0]!='j'];d=np.array([G[c]['thermal'][i]-G[c]['power'][i] for c in I]);print('  mean',{k:round(np.mean([G[c][k][i] for c in I]),1) for k in('base','spread','combined','power','thermal')},'T-P',d.round(1),d.mean().round(2),'se',(d.std(ddof=1)/len(d)**.5).round(2))
