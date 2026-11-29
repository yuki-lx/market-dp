import pandas as pd, numpy as np, json, sys
lst=json.load(open("data/univ/list.json"))
data={}
for t in lst:
    df=pd.read_csv(f"data/univ/{t}.csv",index_col=0,parse_dates=True)
    data[t]=df
idx=sorted(set().union(*[d.index for d in data.values()]))
idx=pd.DatetimeIndex([d for d in idx if pd.Timestamp("2026-01-01")<=d<=pd.Timestamp("2026-11-24")])
M=len(lst); n=len(idx)-1
R=np.zeros((M,n)); AL=np.zeros((M,n)); AS=np.zeros((M,n))
for i,t in enumerate(lst):
    d=data[t].reindex(idx).ffill()
    c=d["Close"].values
    R[i]=c[1:]/c[:-1]-1
    AL[i]=d["Low"].values[1:]/c[:-1]-1
    AS[i]=d["High"].values[1:]/c[:-1]-1
R=np.nan_to_num(R); AL=np.nan_to_num(AL); AS=np.nan_to_num(AS)
np.savez("data/grid.npz",R=R,AL=AL,AS=AS,idx=idx.astype(str),lst=np.array(lst))
print("M",M,"n",n,"date",idx[1].date(),idx[-1].date())

def solve(L,K=10,buf=0.05):
    gL=1+L*R; gS=1-L*R
    okL=(1+L*np.minimum(0,AL))>buf; okS=(1-L*np.maximum(0,AS))>buf
    with np.errstate(divide="ignore",invalid="ignore"):
        logL=np.where(gL>0.02,np.log(np.where(gL>0.02,gL,1)),-1e18)
        logS=np.where(gS>0.02,np.log(np.where(gS>0.02,gS,1)),-1e18)
    logL=np.where(okL,logL,-1e18); logS=np.where(okS,logS,-1e18)
    W=2*M+1
    V=np.full((K+1,W,n+1),-1e18); V[:,:,n]=0.0
    for t in range(n-1,-1,-1):
        for k in range(K,-1,-1):
            fl=V[k,0,t+1]
            if k<K:
                a=logL[:,t]+np.maximum(V[k+1,1:M+1,t+1],V[k+1,0,t+1])
                b=logS[:,t]+np.maximum(V[k+1,M+1:,t+1],V[k+1,0,t+1])
                fl=max(fl,a.max(),b.max())
            V[k,0,t]=fl
            V[k,1:M+1,t]=logL[:,t]+np.maximum(V[k,1:M+1,t+1],V[k,0,t+1])
            V[k,M+1:,t]=logS[:,t]+np.maximum(V[k,M+1:,t+1],V[k,0,t+1])
    # backtrack
    k,t,pos=0,0,0; tr=[]
    while t<n:
        if pos==0:
            if abs(V[k,0,t]-V[k,0,t+1])<1e-10: t+=1; continue
            a=logL[:,t]+np.maximum(V[k+1,1:M+1,t+1],V[k+1,0,t+1]) if k<K else np.full(M,-1e18)
            b=logS[:,t]+np.maximum(V[k+1,M+1:,t+1],V[k+1,0,t+1]) if k<K else np.full(M,-1e18)
            mi=int(np.argmax(np.concatenate([a,b]))); side=1 if mi<M else -1; m=mi%M
            k+=1; pos=(m,side); tr.append({"sym":lst[m],"side":side,"in":str(idx[t].date())}); t+=1
        else:
            m,s=pos; gi=1 if s==1 else M+1+m if s==-1 else 0
            pidx=m if s==1 else M+m
            lg=(logL if s==1 else logS)[m,t]
            if abs(lg+V[k,pidx,t+1]-V[k,pidx,t])<1e-10: t+=1
            else:
                tr[-1]["out"]=str(idx[t].date()); pos=0; t+=1
    if pos!=0: tr[-1]["out"]=str(idx[-1].date())
    return np.exp(V[0,0,0]),tr
for L in (1,2):
    g,tr=solve(L)
    print(f"L={L}  倍数 {g:,.1f}x   -> {20000*g:,.0f} 元   ({len(tr)}笔)")
    if L==2:
        for i,x in enumerate(tr,1):
            d=data[x["sym"]]; c=d["Close"]
            p0=c.loc[:x["in"]].iloc[-1]; p1=c.loc[:x["out"]].iloc[-1]
            r=(p1/p0-1)*100*x["side"]
            print(f'{i:2d} {"多" if x["side"]>0 else "空"} {x["sym"]:10s} {x["in"][5:]}→{x["out"][5:]} {p0:8.1f}→{p1:8.1f} {"+" if r>0 else ""}{r:.1f}%')
