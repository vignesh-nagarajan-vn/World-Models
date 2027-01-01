"""Print the frozen test runs, one shell command per line, for pool.py.  python queue_test.py RESULTS BOOKS COVID_CSV | python pool.py 4

Order matters only for speed. Every run uses `--split test`: seeds, or dates, that no development run touched.
"""
import sys
from domains import DOMAINS
O,B,C=sys.argv[1:4];Q=[]
def job(script,args,name): Q.append(f"python3 {script} {args} --split test >> {O}/{name}.json")
GRID=('spiral','firesale','contagion','switch','reservoirs');TOP={'spiral':.8,'contagion':1.6,'switch':1.3}
for m in('exact shock residual;exact simulator, autodiff;smoothed','smoothed, shock loss;straight-through','evolution strategies'):
    for L in(.5,1.,1.5): Q.append(f"python3 discrete.py {O}/discrete_{L}_{m[:8].replace(' ','_')}.json --L {L} --methods '{m}' --seeds 5 --split test >> {O}/discrete_{L}_{m[:8].replace(' ','_')}.json")
for d in('spiral','firesale','contagion','switch'): Q.append(f"python3 certificate.py {d} {O}/cert_{d}.json --seeds 4 --split test >> {O}/cert_{d}.json")
for lv in('state','county'):
    for m in('shock,log','mae_clip,laplace','mae,mse_clip'): n=f"epi_{lv}_{m.split(',')[0]}";Q.append(f"python3 epidemic.py {C} {O}/{n}.json --level {lv} --methods {m} --seeds 5 --steps 1000 --split test >> {O}/{n}.json")
for p in('maker','liquity'): Q.append(f"python3 onchain.py {B} {O}/onchain_{p}.json --protocol {p} --L .3 --methods 'shock;smoothed' --seeds 3 --steps 400 --split test >> {O}/onchain_{p}.json")
for d in GRID:
    for l in DOMAINS[d].levels:
        for m in('shock','mae_clip','mae','mse_clip'): n=f"grid_{d}_{l}_1.0_{m}";Q.append(f"python3 train.py {d} {l} shift {m} {O}/{n}.json --rel 1.0 --n 1000 --seeds 5 --split test >> {O}/{n}.json")
for d in GRID[:4]:
    l=DOMAINS[d].levels[2]
    for m in('shock','mae_clip'): n=f"low_{d}_{l}_0.33_{m}";Q.append(f"python3 train.py {d} {l} shift {m} {O}/{n}.json --rel .33 --n 1000 --seeds 5 --split test >> {O}/{n}.json")
for d,l in TOP.items():
    for m in('mse','log_clip','huber_clip','laplace_clip','trunc','hig','gauss_ind_clip','pernorm'): n=f"rivals_{d}_{l}_1.0_{m}";Q.append(f"python3 train.py {d} {l} shift {m} {O}/{n}.json --rel 1.0 --n 1000 --seeds 5 --split test >> {O}/{n}.json")
    for m in('shock','mae_clip'): n=f"outnoise_{d}_{l}_1.0_{m}";Q.append(f"python3 train.py {d} {l} output {m} {O}/{n}.json --rel 1.0 --n 1000 --seeds 5 --split test >> {O}/{n}.json")
for m in('shock_maj','shock','mae_clip'): n=f"nonmono_predprey_1.3_1.0_{m}";Q.append(f"python3 train.py predprey 1.3 shift {m} {O}/{n}.json --rel 1.0 --n 1000 --seeds 5 --split test >> {O}/{n}.json")
print('\n'.join(Q))
