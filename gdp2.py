import pandas as pd, numpy as np, json
z=np.load("data/grid.npz",allow_pickle=True)
R,AL,AS=z["R"],z["AL"],z["AS"]; idx=pd.DatetimeIndex(z["idx"]); lst=list(z["lst"])
M,n=R.shape
def solve(L,K=10,buf=0.05):
    gL=1+L*R; gS=1-L*R
    okL=(1+L*np.minimum(0,AL))>buf; okS=(1-L*np.maximum(0,AS))>buf
    logL=np.where(okL&(gL>0.02),np.log(np.maximum(gL,0.02)),-1e18)
    logS=np.where(okS&(gS>0.02),np.log(np.maximum(gS,0.02)),-1e18)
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
    k,t,pos=0,0,0; tr=[]
    while t<n:
        if pos==0:
            if abs(V[k,0,t]-V[k,0,t+1])<1e-9: t+=1; continue
            a=logL[:,t]+np.maximum(V[k+1,1:M+1,t+1],V[k+1,0,t+1])
            b=logS[:,t]+np.maximum(V[k+1,M+1:,t+1],V[k+1,0,t+1])
            mi=int(np.argmax(np.concatenate([a,b]))); side=1 if mi<M else -1; m=mi%M
            k+=1; pos=(m,side); tr.append({"m":m,"side":side,"i0":t}); t+=1
        else:
            m,s=pos; pidx=(m+1) if s==1 else (M+1+m)
            lg=(logL if s==1 else logS)[m,t]
            if abs(lg+V[k,pidx,t+1]-V[k,pidx,t])<1e-9: t+=1
            else: tr[-1]["i1"]=t; pos=0; t+=1
    if pos!=0: tr[-1]["i1"]=n-1
    return V[0,0,0],tr
for L in (1,2):
    val,tr=solve(L)
    prod=1.0; rows=[]
    for x in tr:
        r=(1+R[x["m"],x["i0"]:x["i1"]+1]).prod()-1 if x["i1"]>=x["i0"] else 0
        rr=r if x["side"]>0 else -r
        mult=1+L*rr; prod*=mult
        rows.append((lst[x["m"]],x["side"],str(idx[x["i0"]].date()),str(idx[x["i1"]].date()),rr*100,mult))
    print(f"L={L}  DP倍数={np.exp(val):,.1f}  回溯校验={prod:,.1f}  差额{abs(np.exp(val)-prod)/prod*100:.2f}%")
    for i,(s,sd,d0,d1,rr,mu) in enumerate(rows,1):
        print(f'{i:2d} {"多" if sd>0 else "空"} {s:10s} {d0[5:]}→{d1[5:]} {"+" if rr>0 else ""}{rr:.1f}%  ×{mu:.2f}')
    print()
