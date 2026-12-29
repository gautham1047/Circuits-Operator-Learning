"""resumable queue; lines: outdir|circuit|args. J workers, 1 thread each."""
import subprocess,sys,os,json,time
from concurrent.futures import ThreadPoolExecutor
def run(l):
    d,c,a=l.split('|');d='/home/user/bench/'+d
    if not os.path.exists(d+'/results.json'):
        os.makedirs(d,exist_ok=True)
        with open(d+'/log','w') as f:
            subprocess.run([sys.executable,'/home/user/colm/scripts/dreamplace_thermal.py','--dreamplace','/home/user/DREAMPlace/install','--config',f'/home/user/DREAMPlace/install/test/ispd2005/{c}.json','--out',d,'--ratio','0','--threads','1','--module-cells','20000','--activity','0.05','10',*a.split()],stdout=f,stderr=subprocess.STDOUT)
        try: os.remove(d+'/'+c+'.gp.pl')
        except OSError: pass
    try:
        r=json.load(open(d+'/results.json'));s=f"{l.split('|')[0]:34s} hpwl {r['hpwl']:.4e} ref {r['peak_K_refined']:.2f} t {r['seconds']:.0f}"
    except Exception as e: s=f'{d} FAILED {e}'
    print(time.strftime('%H:%M'),s,flush=True)
L=[l for l in open(sys.argv[1]).read().splitlines() if l.strip()]
with ThreadPoolExecutor(int(sys.argv[2])) as p: list(p.map(run,L))
