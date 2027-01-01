"""Binance public dump, no key: coin-margined contracts with every liquidation order from 2023-06-25 to 2024-10-14, 5-minute bars and open interest from 2022-06.
fetch.py RAW_DIR perp|quarterly I N   (part I of N, so parts can run side by side; finished contracts are skipped)"""
import sys,io,zipfile,urllib.request,urllib.error,re,json,os,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
B='https://data.binance.vision/data/futures/cm/';S3='https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
def get(u,tries=4):
    for k in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'research/1.0'}),timeout=40).read()
        except urllib.error.HTTPError as e:
            if e.code==404: return None
        except Exception: pass
        time.sleep(1+2*k)
    return b''
def table(b,cols=None):
    z=zipfile.ZipFile(io.BytesIO(b));t=z.read(z.namelist()[0]).decode();h=t[:1].isalpha();return pd.read_csv(io.StringIO(t),header=0 if h else None,names=None if h else cols)
K=['open_time','open','high','low','close','volume','close_time','quote_volume','count','taker_buy_volume','taker_buy_quote_volume','ignore']
OUT,kind,I,N=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);t=get(f'{S3}?delimiter=/&prefix=data/futures/cm/daily/liquidationSnapshot/').decode();sy=sorted(x for x in re.findall(r'liquidationSnapshot/([^<]+)/</Prefix>',t) if x.endswith('_PERP')==(kind=='perp'))[I::N];os.makedirs(OUT,exist_ok=True);t0=time.time()
LC=['time','side','order_type','time_in_force','original_quantity','price','average_price','order_status','last_fill_quantity','accumulated_fill_quantity']
with ThreadPoolExecutor(64) as ex:
    for s in sy:
        if os.path.exists(f'{OUT}/{s}_liq.parquet'): continue
        A=list(ex.map(lambda d:get(f'{B}daily/liquidationSnapshot/{s}/{s}-liquidationSnapshot-{d:%Y-%m-%d}.zip'),pd.date_range('2023-06-25','2024-10-14')));M=list(ex.map(lambda d:get(f'{B}daily/metrics/{s}/{s}-metrics-{d:%Y-%m-%d}.zip'),pd.date_range('2022-06-01','2024-10-14')));Q=list(ex.map(lambda d:get(f'{B}monthly/klines/{s}/5m/{s}-5m-{d}.zip'),pd.period_range('2022-06','2024-10',freq='M')))
        a=[table(b,LC) for b in A if b];q=[table(b,K) for b in Q if b];m=[table(b) for b in M if b];bad=sum(b==b'' for b in A+M+Q)
        if not(a and q and m): print(s,'empty',len(a),len(q),len(m),flush=True);continue
        a=pd.concat(a);a['t']=pd.to_datetime(a.time,unit='ms');a=a.drop_duplicates()[['t','side','original_quantity','price','average_price','order_status','accumulated_fill_quantity']];a.to_parquet(f'{OUT}/{s}_liq.parquet')
        k=pd.concat(q)[['open_time','open','high','low','close','volume','taker_buy_volume']];k['t']=pd.to_datetime(k.open_time,unit='ms');k=k.drop(columns='open_time').drop_duplicates('t').set_index('t').sort_index().astype('float32')
        m=pd.concat(m);m['t']=pd.to_datetime(m.create_time).dt.round('5min');m=m.drop_duplicates('t').set_index('t').sort_index()[['sum_open_interest','count_long_short_ratio']];m.columns=['oi','ls'];k.join(m.apply(pd.to_numeric,errors='coerce').astype('float32')).to_parquet(f'{OUT}/{s}.parquet');print(s,len(a),len(k),len(m),'failed',bad,round(time.time()-t0),'s',flush=True)
