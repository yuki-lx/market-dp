import numpy as np, pandas as pd, json, time
import curl_cffi.requests as rq
BYTES=[0]; _o=rq.Session.request
def _p(self,*a,**k):
    r=_o(self,*a,**k); BYTES[0]+=len(r.content); return r
rq.Session.request=_p
import yfinance as yf
PAIRS=["EURUSD=X","GBPUSD=X","USDJPY=X","AUDUSD=X","USDCAD=X","USDCHF=X","NZDUSD=X","USDCNH=X",
       "USDMXN=X","USDZAR=X","USDTRY=X","USDBRL=X","USDINR=X","USDKRW=X","EURJPY=X","GBPJPY=X"]
d=yf.download(PAIRS,period="1y",interval="1d",group_by="ticker",auto_adjust=False,progress=False,threads=4)
print("traffic %.2f MB"%(BYTES[0]/1e6))
ok={}
for p in PAIRS:
    try:
        df=d[p].dropna(subset=["Close"])
        df=df.loc["2026-01-01":"2026-11-24"]
        if len(df)>150: ok[p]=df
    except Exception: pass
print("pairs ok",len(ok))
idx=pd.DatetimeIndex(sorted(set().union(*[x.index for x in ok.values()])))
pairs=list(ok); M=len(pairs); n=len(idx)-1
P=np.ones((M,n+1)); ALO=np.zeros((M,n+1)); AHI=np.zeros((M,n+1))
for i,p in enumerate(pairs):
    c=ok[p].reindex(idx).ffill()["Close"].values
    lo=ok[p].reindex(idx).ffill()["Low"].values; hi=ok[p].reindex(idx).ffill()["High"].values
    P[i]=c/c[0]; ALO[i,1:]=lo[1:]/c[:-1]; AHI[i,1:]=hi[1:]/c[:-1]
np.savez("data/fx.npz",P=P,LO=ALO,HI=AHI,idx=idx.astype(str),pairs=np.array(pairs))
print("grid",M,n,idx[0].date(),idx[-1].date())
for p in pairs:
    c=ok[p]["Close"]; print(f"{p:10s} {c.iloc[0]:.4f} -> {c.iloc[-1]:.4f}  {(c.iloc[-1]/c.iloc[0]-1)*100:+.1f}%")
