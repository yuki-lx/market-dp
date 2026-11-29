import numpy as np, pandas as pd, json
z=np.load("data/fx.npz",allow_pickle=True)
P,LO,HI=z["P"],z["LO"],z["HI"]; idx=pd.DatetimeIndex(z["idx"]); pairs=list(z["pairs"]); M,n=P.shape[0],P.shape[1]-1
def solve(L,K=10,so=0.5):
    """so: 爆仓线 权益/保证金, 0.5 = 经纪商 50% 强平"""
    B=np.full((K+1,n+1),-np.inf); B[0,:]=0.0
    CH=np.full((K+1,n+1),-1,dtype=np.int64)
    for k in range(1,K+1):
        best=B[k-1].copy(); ch=np.full(n+1,-1,dtype=np.int64)
        for a in range(n):
            if not np.isfinite(B[k-1,a]): continue
            rr=P[:,a+1:]/P[:,a:a+1]-1
            lo=np.minimum.accumulate(LO[:,a+1:],axis=1)/P[:,a:a+1]-1
            hi=np.maximum.accumulate(HI[:,a+1:],axis=1)/P[:,a:a+1]-1
            gL=1+L*rr; gS=1-L*rr
            # 保证金水平 = 权益/保证金 = (1+L*move)  (保证金 = 名义/L ... 简化: 权益>=so 即未强平)
            vL=np.where((1+L*np.minimum(0,lo)>so)&(gL>0),np.log(np.maximum(gL,1e-12)),-np.inf)
            vS=np.where((1-L*np.maximum(0,hi)>so)&(gS>0),np.log(np.maximum(gS,1e-12)),-np.inf)
            v=np.vstack([vL,vS]); mi=np.argmax(v,axis=0); bv=v[mi,np.arange(v.shape[1])]
            cand=B[k-1,a]+bv; cur=best[a+1:]; imp=cand>cur
            if imp.any():
                ii=np.where(imp)[0]; best[a+1+ii]=cand[ii]; ch[a+1+ii]=a*(2*M)+mi[ii]
        B[k]=best; CH[k]=ch
    k,t=K,n; tr=[]
    while k>0 and t>0:
        c=CH[k,t]
        if c<0: t-=1; continue
        a=c//(2*M); code=int(c%(2*M)); m=code%M; side=1 if code<M else -1
        tr.append({"m":m,"side":side,"i0":a,"i1":t}); k-=1; t=a
    tr.reverse()
    logs=0.0
    for x in tr:
        rr=P[x["m"],x["i1"]]/P[x["m"],x["i0"]]-1
        logs+=np.log(1+L*rr*x["side"])
    return B[K,n],logs,tr
res={}
for L in (10,30,50,100,500):
    v,lg,tr=solve(L)
    ok=abs(v-lg)<1e-6
    print(f"L={L:3d}: {np.exp(lg):,.1f}倍 -> {20000*np.exp(lg):,.0f}元   笔数{len(tr)} 一致={ok}")
    res[L]=(np.exp(lg),tr)
v,tr=res[30][1]
print("\nL=30 路径:")
for i,x in enumerate(tr,1):
    rr=P[x["m"],x["i1"]]/P[x["m"],x["i0"]]-1
    print(f'{i:2d} {"多" if x["side"]>0 else "空"} {pairs[x["m"]]:10s} {str(idx[x["i0"]].date())[5:]}→{str(idx[x["i1"]].date())[5:]} {"+" if rr*x["side"]>0 else ""}{rr*100*x["side"]:.2f}% ×{1+30*rr*x["side"]:.2f}')
json.dump({str(k):[[pairs[x["m"]],x["side"],str(idx[x["i0"]].date()),str(idx[x["i1"]].date())] for x in v[1]] for k,v in res.items()},open("data/fx_trades.json","w"))
