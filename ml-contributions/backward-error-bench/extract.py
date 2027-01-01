"""Keyless column-pruned extract of MakerDAO (Vat, Spotter, Dog, Cat) and Liquity v1 logs from AWS Open Data."""
import urllib.request,re,struct,io,sys,os,time,datetime as dt
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor,as_completed
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
B='https://aws-public-blockchain.s3.us-east-2.amazonaws.com/'
ADDR={a.lower() for a in ('0x35D1b3F3D7966A1DFe207aa4514C12a259A0492B','0x65C79fcB50Ca1594B025960e539eD7A9a6D434A3','0x135954d155898D42C90D2a57824C690e0c7BEf1B',
 '0xa5679C04fc3d9d8b0AaB1F0ab83555b301cA70Ea','0x78F2c2AF65126834c51822F56Be0d7469D7A523E','0xA39739EF8b0231DbFA0DcdA07d7e29faAbCf4bb2','0x24179CD81c9e782A4096035f7eC97fB8B783e007','0x4c517D4e2C851CA76d7eC94B805269Df0f2201De')}
COLS=['address','topics.list.element','data','block_number','log_index','block_timestamp']
def get(u,a=None,b=None):
    for k in range(6):
        try:
            r=urllib.request.Request(u,headers={} if a is None else {'Range':f'bytes={a}-{b}'}); x=urllib.request.urlopen(r,timeout=60).read()
            if a is None or len(x)==b-a+1: return x
        except Exception as e:
            if k==5: raise
        time.sleep(1.5**k)
    raise IOError('short read')
class Sparse(io.RawIOBase):
    def __init__(s,n,u=None): s.n=n;s.p=0;s.seg=[];s.u=u
    def add(s,a,b): s.seg.append((a,a+len(b),b))
    def readable(s): return True
    def seekable(s): return True
    def seek(s,o,w=0): s.p={0:o,1:s.p+o,2:s.n+o}[w]; return s.p
    def tell(s): return s.p
    def read(s,k=-1):
        if k<0:k=s.n-s.p
        for a,b,x in s.seg:
            if a<=s.p and s.p+k<=b: y=x[s.p-a:s.p-a+k]; s.p+=k; return y
        y=get(s.u,s.p,s.p+k-1);s.p+=k;return y
def day(d,out):
    f=f'{out}/{d}.parquet'
    if os.path.exists(f): return d,-1,0
    x=get(f'{B}?list-type=2&prefix=v1.0/eth/logs/date={d}/').decode(); tabs=[];rd=0
    ks=re.findall('<Key>(.*?)</Key>',x);ns=[int(v) for v in re.findall('<Size>(\\d+)',x)];ks,ns=zip(*[(k,n) for k,n in zip(ks,ns) if n]) if any(ns) else ((),())   # some days list an empty folder
    if not ks: return d,None,0
    with ThreadPoolExecutor(8) as ex:
        for k,n in zip(ks,ns):
            u=B+k;t=get(u,n-65536,n-1);L=struct.unpack('<I',t[-8:-4])[0]; assert L+8<=65536
            S=Sparse(n,u);S.add(n-65536,t);S.add(0,b'PAR1');pf=pq.ParquetFile(S);md=pf.metadata
            for g in range(md.num_row_groups):
                rg=md.row_group(g);jobs=[]
                for i in range(rg.num_columns):
                    c=rg.column(i)
                    if c.path_in_schema in COLS:
                        a=c.data_page_offset if not c.dictionary_page_offset else min(c.dictionary_page_offset,c.data_page_offset);m=c.total_compressed_size;P=16<<20
                        jobs.append((a,m,[ex.submit(get,u,a+o,min(a+o+P,a+m)-1) for o in range(0,m,P)]))
                T=Sparse(n,u);T.seg=list(S.seg)
                for a,m,fs in jobs: T.add(a,b''.join(q.result() for q in fs));rd+=m
                p2=pq.ParquetFile(T,metadata=md)
                ad=p2.read_row_group(g,columns=['address'],use_threads=False)['address']
                mk=pc.is_in(ad,value_set=pa.array(sorted(ADDR)))
                if not pc.any(mk).as_py(): continue
                tabs.append(p2.read_row_group(g,columns=['address','topics','data','block_number','log_index','block_timestamp'],use_threads=False).filter(mk))
    if tabs:
        tb=pa.concat_tables(tabs);pq.write_table(tb,f+'.tmp',compression='zstd');os.replace(f+'.tmp',f);return d,tb.num_rows,rd
    open(f+'.none','w').close();return d,0,rd
if __name__=='__main__':
    out,a,b,w=sys.argv[1],dt.date.fromisoformat(sys.argv[2]),dt.date.fromisoformat(sys.argv[3]),int(sys.argv[4]);os.makedirs(out,exist_ok=True)
    ds=[str(a+dt.timedelta(i)) for i in range((b-a).days+1)];ds=[d for d in ds if not os.path.exists(f'{out}/{d}.parquet')];t0=time.time();tot=0;n=0
    with ProcessPoolExecutor(w) as ex:
        for q in as_completed([ex.submit(day,d,out) for d in ds]):
            try:r=q.result()
            except Exception as e: print('FAIL',repr(e)[:200],flush=True);continue
            tot+=r[2];n+=1
            if n%50==0 or len(ds)<6: print(n,len(ds),r,f'{tot/1e9:.1f}GB {tot/1e6/(time.time()-t0):.0f}MB/s {time.time()-t0:.0f}s',flush=True)
    print('DONE',n,f'{tot/1e9:.1f}GB {time.time()-t0:.0f}s',flush=True)
