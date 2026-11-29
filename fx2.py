import numpy as np, pandas as pd
import curl_cffi.requests as rq
BYTES=[0]; _o=rq.Session.request
def _p(self,*a,**k):
    r=_o(self,*a,**k); BYTES[0]+=len(r.content); return r
rq.Session.request=_p
import yfinance as yf
pairs=list(np.load("data/fx.npz",allow_pickle=True)["pairs"])
d=yf.download(pairs,period="1y",interval="1d",group_by="ticker",auto_adjust=False,progress=False,threads=4)
print("traffic %.2f MB"%(BYTES[0]/1e6))
idx=pd.DatetimeIndex(np.load("data/fx.npz",allow_pickle=True)["idx"])
M=len(pairs); n=len(idx)-1
P=np.ones((M,n+1)); ADV_L=np.ones((M,n+1)); ADV_S=np.ones((M,n+1))
for i,p in enumerate(pairs):
    df=d[p].reindex(idx).ffill()
    c=df["Close"].values; o=df["Open"].values; lo=df["Low"].values; hi=df["High"].values
    P[i]=c/c[0]
    pc=np.roll(c,1); pc[0]=c[0]
    ADV_L[i,1:]=np.minimum(lo[1:],o[1:])/pc[1:]
    ADV_S[i,1:]=np.maximum(hi[1:],o[1:])/pc[1:]
np.savez("data/fx2.npz",P=P,ADVL=ADV_L,ADVS=ADV_S,idx=idx.astype(str),pairs=np.array(pairs))
print("ok",M,n)
