"""Score cooling-blind placements (baseline, spreading, charge, power-only) in each cooling case with the sublayered solver. usage: cscore.py circuit seeds..."""
import sys,os,json,glob,re,numpy as np,logging
sys.path[:0]=['/home/user/colm','/home/user/DREAMPlace/install','/home/user/DREAMPlace/install/dreamplace'];os.chdir('/home/user/DREAMPlace/install');logging.disable(50)
import dreamplace.Params as P,dreamplace.PlaceDB as D
import thermal_op.dreamplace_thermal as T
from thermal_op.cooling import *
from thermal_op.placement import SolverThermal
import torch;torch.set_num_threads(1)
B='/home/user/bench/';c=sys.argv[1];seeds=list(map(int,sys.argv[2:]))
p=P.Params();p.load(f'test/ispd2005/{c}.json');p.gpu=0;db=D.PlaceDB();db(p)
PK=dict(side=25e-3,t_die=400e-6,k_die=130.0,t_tim=30e-6,k_tim=8.0,t_spr=3e-3,side_spr=45e-3,t_sink=6e-3,side_sink=90e-3,r_convec=0.03)
M={k:SolverThermal(with_cooling(PK,k),64,True) for k in CASES};out={}
for s in seeds:
    pw=T.synthetic_power(db,300.,seed=s,block=20000,activity=(.05,10))
    if c=='adaptec1': fs=[f for f in glob.glob(B+'a1/td*/')+[B+'a1/base/']]+glob.glob(B+f'a1n/P*_s{s}/')+glob.glob(B+f'a1c/M_*_s{s}/')+glob.glob(B+f'a1n/T*_s{s}/')
    else: fs=[f for f in glob.glob(B+c+'n/*/')]
    for f in fs:
        n=re.sub(r'_s\d$','',f.split('/')[-2]);r=json.load(open(f+'results.json'))
        if r.get('gp') and r['gp']['hpwl']/r['hpwl']>1.1: continue
        pos=np.load(f+'result.npz')['pos'].astype(float);db.num_filler_nodes=len(pos)//2-db.num_physical_nodes
        t=None
        for k,m in M.items():
            t=T.ThermalTerm(db,pw,25e-3,m,n=64);out.setdefault(f'{c}_s{s}',{}).setdefault(k,{})[n]=(r['hpwl'],float(t.peak_map(torch.as_tensor(pos)).max()))
json.dump(out,open(B+f'cscore_{c}.json','w'))
for a,b in out.items():
    for k,v in b.items(): print('RES',a,k,'base %.1f'%v['base'][1],{n:round(x[1],1) for n,x in v.items() if n in('td0.72','M_w0.15','M_w0.3','P_p90e1r3','P_p75e1r2','T_p90e5r3')})
