"""Run shell commands from stdin, `n` at a time, skipping any whose last word (the output file) exists."""
import sys,subprocess,os,time
from concurrent.futures import ThreadPoolExecutor
n=int(sys.argv[1]);C=[l.strip() for l in sys.stdin if l.strip()]
def go(c):
    cmd,out=c.rsplit(' >> ',1);t=time.time()
    if os.path.exists(out): return
    r=subprocess.run(cmd+f' > {out}.log 2>&1',shell=True);print(('done ' if r.returncode==0 else 'FAILED ')+os.path.basename(out),round(time.time()-t),'s',flush=True)
with ThreadPoolExecutor(n) as ex: list(ex.map(go,C))
