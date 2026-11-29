import numpy as np, pandas as pd, json
z=np.load("data/fx2.npz",allow_pickle=True)
P,ADVL,ADVS=z["P"],z["ADVL"],z["ADVS"]; idx=pd.DatetimeIndex(z["idx"]); pairs=list(z["pairs"])
M,n=P.shape[0],P.shape[1]-1
CARRY={"USDTRY=X":0.40,"USDZAR=X":0.08,"USDMXN=X":0.08,"USDBRL=X":0.12,"USDINR=X":0.05}
def solve(L,K=10,so=0.5,swap=True):
    B=np.full((K+1,n+1),-np.inf); B[0,:]=0.0
    CH=np.full((K+1,n+1),-1,dtype=np.int64)
    cy=np.array([CARRY.get(p,0.0) for p in pairs])[:,None]
    for k in range(1,K+1):
        best=B[k-1].copy(); ch=np.full(n+1,-1,dtype=np.int64)
        for a in range(n):
            if not np.isfinite(B[k-1,a]): continue
            rr=P[:,a+1:]/P[:,a:a+1]-1
            T=(np.arange(a+1,n+1)-a)[None,:]/252.0
            lo=np.minimum.accumulate(ADVL[:,a+1:],axis=1)/P[:,a:a+1]-1
            hi=np.maximum.accumulate(ADVS[:,a+1:],axis=1)/P[:,a:a+1]-1
            sw=cy*T if swap else 0
            gL=1+L*rr-L*sw; gS=1-L*rr+L*sw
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
    logs=0.0; cyA=np.array([CARRY.get(p,0.0) for p in pairs])
    for x in tr:
        rr=P[x["m"],x["i1"]]/P[x["m"],x["i0"]]-1; T=(x["i1"]-x["i0"])/252
        sw=cyA[x["m"]]*T if swap else 0
        logs+=np.log(max(1+L*rr*x["side"]-L*sw*x["side"],1e-12))
    return B[K,n],logs,tr
for sw in (False,True):
    print("含隔夜费:" if sw else "不含隔夜费:")
    for L in (30,50,100,500):
        v,lg,tr=solve(L,swap=sw)
        print(f"  L={L:3d}: {np.exp(lg):,.0f}倍 -> {20000*np.exp(lg):,.0f}元  {len(tr)}笔 一致={abs(v-lg)<1e-6}")
v,lg,tr=solve(30,swap=True)
print("\nL=30 含隔夜费 路径:")
for i,x in enumerate(tr,1):
    rr=P[x["m"],x["i1"]]/P[x["m"],x["i0"]]-1
    print(f'{i:2d} {"多" if x["side"]>0 else "空"} {pairs[x["m"]]:10s} {str(idx[x["i0"]].date())[5:]}→{str(idx[x["i1"]].date())[5:]} {"+" if rr*x["side"]>0 else ""}{rr*100*x["side"]:+.2f}%')
json.dump([[pairs[x["m"]],x["side"],str(idx[x["i0"]].date()),str(idx[x["i1"]].date())] for x in tr],open("data/fx_best.json","w"))
