import numpy as np, pandas as pd, json
z=np.load("data/grid.npz",allow_pickle=True)
R,AL,AS=z["R"],z["AL"],z["AS"]; idx=pd.DatetimeIndex(z["idx"]); lst=list(z["lst"]); M,n=R.shape
P=np.ones((M,n+1)); P[:,1:]=np.cumprod(1+R,axis=1)
LO=np.zeros((M,n+1)); HI=np.zeros((M,n+1))
LO[:,1:]=P[:,:-1]*(1+AL); HI[:,1:]=P[:,:-1]*(1+AS)
def solve(L,K=10,buf=0.05):
    B=np.full((K+1,n+1),-np.inf); B[0,:]=0.0
    CH=np.full((K+1,n+1),-1,dtype=np.int64)   # 编码 a*(2M)+m*2+(side==-1)
    for k in range(1,K+1):
        best=B[k-1].copy(); ch=np.full(n+1,-1,dtype=np.int64)
        for a in range(n):
            if not np.isfinite(B[k-1,a]): continue
            rr=P[:,a+1:]/P[:,a:a+1]-1
            lo=np.minimum.accumulate(LO[:,a+1:],axis=1)/P[:,a:a+1]-1
            hi=np.maximum.accumulate(HI[:,a+1:],axis=1)/P[:,a:a+1]-1
            gL=1+L*rr; gS=1-L*rr
            vL=np.where((1+L*np.minimum(0,lo)>buf)&(gL>0),np.log(np.maximum(gL,1e-12)),-np.inf)
            vS=np.where((1-L*np.maximum(0,hi)>buf)&(gS>0),np.log(np.maximum(gS,1e-12)),-np.inf)
            v=np.vstack([vL,vS])
            mi=np.argmax(v,axis=0); bv=v[mi,np.arange(v.shape[1])]
            cand=B[k-1,a]+bv
            cur=best[a+1:]
            imp=cand>cur
            if imp.any():
                ii=np.where(imp)[0]
                best[a+1+ii]=cand[ii]
                ch[a+1+ii]=(a*(2*M))+(mi[ii])   # mi 编码: m*2 + (0长/1短)
        B[k]=best; CH[k]=ch
    # 回溯
    k,t=K,n; tr=[]
    while k>0 and t>0:
        c=CH[k,t]
        if c<0: t-=1; continue
        a=c//(2*M); code=c%(2*M); m=code%M; side=1 if code<M else -1
        tr.append({"m":m,"side":side,"i0":a,"i1":t}); k-=1; t=a
    tr.reverse()
    # 校验
    logs=0.0
    for x in tr:
        rr=P[x["m"],x["i1"]]/P[x["m"],x["i0"]]-1
        logs+=np.log(1+L*rr*x["side"])
    return B[K,n],logs,tr
for L in (1,2,3):
    v,lg,tr=solve(L)
    print(f"L={L}: DP={np.exp(v):,.1f}x 重建={np.exp(lg):,.1f}x 一致={abs(v-lg)<1e-6} {len(tr)}笔 -> {20000*np.exp(lg):,.0f}元")
v,lg,tr=solve(2)
print()
for i,x in enumerate(tr,1):
    rr=P[x["m"],x["i1"]]/P[x["m"],x["i0"]]-1
    print(f'{i:2d} {"多" if x["side"]>0 else "空"} {lst[x["m"]]:10s} {str(idx[x["i0"]].date())[5:]}→{str(idx[x["i1"]].date())[5:]} {"+" if rr*x["side"]>0 else ""}{rr*100*x["side"]:.1f}% ×{1+2*rr*x["side"]:.2f}')
json.dump([{"sym":lst[x["m"]],"side":x["side"],"in":str(idx[x["i0"]].date()),"out":str(idx[x["i1"]].date())} for x in tr],open("data/best_trades.json","w"))
