"""Print every test run, one per line: LOG COMMAND.   queue_test.py STEPS.npz CHAIN.npz DEV_RUNS OUT_DIR LOG_DIR [1|2]
Part 1: ours, ablations, GRU, SSM, trees, on-chain.  Part 2: transformer, First Passage Attention, Preisach, memoryless.  The learning rate of a sequence rival is the winner of its development grid."""
import sys,json
steps,ch,dev,out,log=sys.argv[1:6];part=sys.argv[6] if len(sys.argv)>6 else '12';J=[]
lr=lambda m,mo:json.load(open(f'{dev}/{m}_{mo}_0.json'))['info']['lr']
perp=lambda m,mo,s,x='':J.append((f'{m}_{mo}_{s}',f'python3 perp.py {steps} test {m} {mo} {s} {out}/perp{x}'))
chain=lambda m,mo,s:J.append((f'chain_{m}_{mo}_{s}',f'python3 chain.py {ch} test {m} {mo} {s} {out}/chain'))
if '1' in part:
    for s in(0,1,2):
        for mo in('calm','all'): perp('fragility',mo,s)
    for s in(0,1,2):
        for m in('gru','ssm'):
            for mo in('calm','all'): perp(m,mo,s,f' --lr {lr(m,mo)}')
    J.append(('trees',f'python3 trees.py {steps} test {out}/perp'))
    for a in('fresh','noassim','noadapt','noassim-noadapt','eraseall','noerase','flat','norush','heatmap'): perp('fragility-'+a,'calm',0)
    for m in('fragility','gbm','loglinear'):
        for mo in('all','calm'): chain(m,mo,0)
    for m in('mean','fragility-fresh','fragility-noassim','fragility-noerase','fragility-flat'): chain(m,'all',0)
    for s in(0,1,2):
        for m in('gru','ssm'): chain(m,'all',s)
    for m in('gru','ssm'): chain(m,'calm',0)
if '2' in part:
    for m in('transformer','fpa','preisach','nomem'):
        for mo in('calm','all'): perp(m,mo,0,f' --lr {lr(m,mo)}')
for n,c in J: print(f'{log}/t_{n}.log {c}')
