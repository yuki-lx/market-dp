import numpy as np, pandas as pd
import curl_cffi.requests as rq
BYTES=[0]; _o=rq.Session.request
def _p(self,*a,**k):
    r=_o(self,*a,**k); BYTES[0]+=len(r.content); return r
rq.Session.request=_p
import yfinance as yf
pairs=list(np.load("data/fx.npz",allow_pickle=True)["pairs"])
d=yf.download(pairs,period="1y",interval="1d",group_by="ticker",auto_adjust=False,progress=False,threads=4)
idx=pd.DatetimeIndex(sorted(set().union(*[d[p].dropna(subset=["Close"]).loc["2026-01-01":"2026-11-24"].index for p in pairs])))
C=np.zeros((len(pairs),len(idx))); LO=C.copy(); HI=C.copy(); OP=C.copy()
for i,p in enumerate(pairs):
    df=d[p].dropna(subset=["Close"]).reindex(idx).ffill().bfill()
    C[i]=df["Close"].values; LO[i]=df["Low"].values; HI[i]=df["High"].values; OP[i]=df["Open"].values
np.savez("data/fx3.npz",C=C,LO=LO,HI=HI,OP=OP,idx=idx.astype(str),pairs=np.array(pairs))
print("traffic %.2fMB  shape"%(BYTES[0]/1e6),C.shape)
