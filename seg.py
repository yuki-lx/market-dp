import numpy as np, pandas as pd
z=np.load("data/grid.npz",allow_pickle=True)
R,AL,AS=z["R"],z["AL"],z["AS"]; idx=pd.DatetimeIndex(z["idx"]); lst=list(z["lst"]); M,n=R.shape
P=np.ones((M,n+1)); P[:,1:]=np.cumprod(1+R,axis=1)     # 归一化价格
LO=np.zeros((M,n+1)); HI=np.zeros((M,n+1))
LO[:,1:]=P[:,:-1]*(1+AL); HI[:,1:]=P[:,:-1]*(1+AS)
def segs(L,buf=0.05):
    """返回 rr[a,t] 与可行性，长/短"""
    K=10
    B=np.full((K+1,n+1),-np.inf); B[0,:]=0.0
    act={}
    for k in range(1,K+1):
        B[k]=B[k-1].copy()
        for a in range(n):
            if not np.isfinite(B[k-1,a]): continue
            sl=slice(a+1,n+1)
            rr=P[:,sl]/P[:,a]-1
            advL=LO[:,sl].min(axis=1,keepdims=True)  # placeholder
            # 用累计极值算每条路径最差
            lo=np.minimum.accumulate(LO[:,a+1:],axis=1)/P[:,a]-1
            hi=np.maximum.accumulate(HI[:,a+1:],axis=1)/P[:,a]-1
            okL=(1+L*np.minimum(0,lo))>buf
            okS=(1-L*np.maximum(0,hi))>buf
            gL=1+L*rr; gS=1-L*rr
            vL=np.where(okL&(gL>0),np.log(np.maximum(gL,1e-12)),-np.inf)
            vS=np.where(okS&(gS>0),np.log(np.maximum(gS,1e-12)),-np.inf)
            best=np.maximum(vL,vS)
            mi=np.argmax(best,axis=0); bv=best[mi,range(best.shape[1])]
            cand=B[k-1,a]+bv
            better=cand>B[k,sl]
            if better.any():
                ii=np.where(better)[0]
                B[k,sl][ii]=cand[ii]
                for j in ii: act[(k,a+1+j//1 if False else (k,a+1+int(j)))]=None
                for j in ii:
                    t=a+1+int(j); act[(k,t)]=(a,int(mi[j])//1,int(mi[j]))
    return B,act
