import numpy as np, pandas as pd, json
z=np.load("data/fx3.npz",allow_pickle=True)
C,LO,HI,OP=z["C"],z["LO"],z["HI"],z["OP"]; idx=pd.DatetimeIndex(z["idx"]); pairs=list(z["pairs"])
M,n=C.shape[0],C.shape[1]-1
CARRY={"USDTRY=X":0.40,"USDZAR=X":0.08,"USDMXN=X":0.08,"USDBRL=X":0.12,"USDINR=X":0.05}
cy=np.array([CARRY.get(p,0.0) for p in pairs])[:,None]
def solve(L,K=10,so=0.5,swap=True):
    B=np.full((K+1,n+1),-np.inf); B[0,:]=0
    CH=np.full((K+1,n+1),-1,dtype=np.int64)
    for k in range(1,K+1):
        best=B[k-1].copy(); ch=np.full(n+1,-1,dtype=np.int64)
        for a in range(n):
            if not np.isfinite(B[k-1,a]): continue
            P0=C[:,a:a+1]
            rr=C[:,a+1:]/P0-1
            T=(np.arange(a+1,n+1)-a)[None,:]/252.0
            # 逆向: 多头看最低(含开盘跳空), 空头看最高
            lo=np.minimum.accumulate(np.minimum(LO[:,a+1:],OP[:,a+1:]),axis=1)/P0-1
            hi=np.maximum.accumulate(np.maximum(HI[:,a+1:],OP[:,a+1:]),axis=1)/P0-1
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
    logs=0.0; rows=[]
    for x in tr:
        m,s,i0,i1=x["m"],x["side"],x["i0"],x["i1"]
        rr=C[m,i1]/C[m,i0]-1; T=(i1-i0)/252
        sw=cy[m,0]*T if swap else 0
        g=1+L*rr*s-L*sw*s; logs+=np.log(max(g,1e-12))
        if s>0: adv=np.minimum(LO[m,i0+1:i1+1],OP[m,i0+1:i1+1]).min()/C[m,i0]-1
        else:   adv=np.maximum(HI[m,i0+1:i1+1],OP[m,i0+1:i1+1]).max()/C[m,i0]-1
        rows.append((pairs[m],s,i0,i1,rr*s,g,adv))
    return B[K,n],logs,tr,rows
for L in (10,20,30,50,100):
    v,lg,tr,_=solve(L)
    print(f"L={L:3d}: {np.exp(lg):>18,.0f}倍 -> {20000*np.exp(lg):>22,.0f}元  {len(tr)}笔 一致={abs(v-lg)<1e-6}")
v,lg,tr,rows=solve(30)
print("\nL=30 (含隔夜费) 明细:")
for i,(p,s,i0,i1,rr,g,adv) in enumerate(rows,1):
    print(f'{i:2d} {"多" if s>0 else "空"} {p:10s} {str(idx[i0].date())[5:]}→{str(idx[i1].date())[5:]} 标的{rr*100:+6.2f}% 权益×{g:5.2f} 最差逆向{adv*100:+6.2f}%')
json.dump([[r[0],r[1],str(idx[r[2]].date()),str(idx[r[3]].date())] for r in rows],open("data/fx_best.json","w"))
