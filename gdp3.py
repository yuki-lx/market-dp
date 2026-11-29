import pandas as pd, numpy as np
z=np.load("data/grid.npz",allow_pickle=True)
R,AL,AS=z["R"],z["AL"],z["AS"]; idx=pd.DatetimeIndex(z["idx"]); lst=list(z["lst"]); M,n=R.shape
K=10
def solve(L,buf=0.05):
    gL=1+L*R; gS=1-L*R
    okL=(1+L*np.minimum(0,AL))>buf; okS=(1-L*np.maximum(0,AS))>buf
    logL=np.where(okL&(gL>0.02),np.log(np.maximum(gL,0.02)),-np.inf)
    logS=np.where(okS&(gS>0.02),np.log(np.maximum(gS,0.02)),-np.inf)
    W=2*M+1
    V=np.full((K+1,W,n+1),-np.inf); V[:,:,n]=0.0
    E=np.zeros((K+1,n),dtype=np.int32)-1      # 平仓态: -1=空仓等待, 否则 m*2+side
    H=np.zeros((K+1,W,n),dtype=bool)          # 持仓态: True=继续持有
    for t in range(n-1,-1,-1):
        for k in range(K,-1,-1):
            a=np.full(M,-np.inf); b=np.full(M,-np.inf)
            if k<K:
                a=logL[:,t]+np.maximum(V[k+1,1:M+1,t+1],V[k+1,0,t+1])
                b=logS[:,t]+np.maximum(V[k+1,M+1:,t+1],V[k+1,0,t+1])
            best=V[k,0,t+1]; arg=-1
            if a.max()>best: best=a.max(); arg=int(np.argmax(a))*2+0
            if b.max()>best: best=b.max(); arg=int(np.argmax(b))*2+1
            V[k,0,t]=best; E[k,t]=arg
            V[k,1:M+1,t]=logL[:,t]+np.maximum(V[k,1:M+1,t+1],V[k,0,t+1])
            V[k,M+1:,t]=logS[:,t]+np.maximum(V[k,M+1:,t+1],V[k,0,t+1])
            H[k,1:M+1,t]=V[k,1:M+1,t+1]>=V[k,0,t+1]
            H[k,M+1:,t]=V[k,M+1:,t+1]>=V[k,0,t+1]
    # 重建
    k,t,pos=0,0,0; tr=[]
    while t<n:
        if pos==0:
            arg=E[k,t]
            if arg<0: t+=1; continue
            m,side=arg//2,(1 if arg%2==0 else -1)
            k+=1; pos=(m,side); tr.append({"m":m,"side":side,"i0":t}); t+=1
        else:
            m,s=pos; pidx=(m+1) if s==1 else (M+1+m)
            if H[k,pidx,t]: t+=1
            else: tr[-1]["i1"]=t; pos=0; t+=1
    if pos!=0: tr[-1]["i1"]=n-1
    # 校验: 累加日志
    logs=0.0
    for x in tr:
        sl=(logL if x["side"]==1 else logS)[x["m"], x["i0"]:x["i1"]+1]
        logs+=sl.sum()
    return V[0,0,0], logs, tr
for L in (1,2,3):
    v,lg,tr=solve(L)
    print(f"L={L}: DP={np.exp(v):,.1f}x  重建={np.exp(lg):,.1f}x  一致={abs(v-lg)<1e-6}  {len(tr)}笔  -> {20000*np.exp(lg):,.0f}元")
v,lg,tr=solve(2)
print()
for i,x in enumerate(tr,1):
    r=(1+R[x["m"],x["i0"]:x["i1"]+1]).prod()-1
    print(f'{i:2d} {"多" if x["side"]>0 else "空"} {lst[x["m"]]:10s} {str(idx[x["i0"]].date())[5:]}→{str(idx[x["i1"]].date())[5:]} {"+" if r*x["side"]>0 else ""}{r*100*x["side"]:.1f}%  ×{1+2*r*x["side"]:.2f}')
