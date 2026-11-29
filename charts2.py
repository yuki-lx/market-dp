import numpy as np, pandas as pd, glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import log,sqrt,exp
from statistics import NormalDist
N=NormalDist().cdf
plt.rcParams["font.sans-serif"]=["Droid Sans Fallback","HYQiHei 40","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False
plt.rcParams["figure.facecolor"]="white"
def bs(S,K,T,r,sig,typ="c"):
    if T<=0: return (max(0,S-K) if typ=="c" else max(0,K-S)),(1.0 if S>K else 0.0)
    d1=(log(S/K)+(r+sig*sig/2)*T)/(sig*sqrt(T)); d2=d1-sig*sqrt(T)
    return (S*N(d1)-K*exp(-r*T)*N(d2),N(d1)) if typ=="c" else (K*exp(-r*T)*N(-d2)-S*N(-d1),N(d1)-1)

# ---------------- 图6: 对冲策略 ----------------
S0=165.05; sig=0.55; r=0.04; T=30/365
Kp=160; Kc=175; Kp2=150; Kc2=180
put_p=bs(S0,Kp,T,r,sig,"p")[0]; call_c=bs(S0,Kc,T,r,sig,"c")[0]
put_p2=bs(S0,Kp2,T,r,sig,"p")[0]; call_c2=bs(S0,Kc2,T,r,sig,"c")[0]
S=np.linspace(120,220,500)
fig,ax=plt.subplots(2,2,figsize=(10,8))
# 保护性看跌
ax[0,0].plot(S,S-S0,color="#888",lw=1.2,label="裸持有股票")
ax[0,0].plot(S,(S-S0)+np.maximum(Kp-S,0)-put_p,color="#2980b9",lw=2,label=f"持股+买 put@{Kp}（保费 {put_p:.2f}）")
ax[0,0].axhline(-put_p,ls=":",color="#2980b9",lw=.8)
ax[0,0].set_title("① 保护性看跌：给持仓买保险",fontsize=10)
ax[0,0].annotate(f"最大亏损 {-put_p:.1f}",xy=(120,-put_p),xytext=(10,12),textcoords="offset points",fontsize=8,color="#2980b9")
# 备兑看涨
ax[0,1].plot(S,S-S0,color="#888",lw=1.2,label="裸持有股票")
ax[0,1].plot(S,(S-S0)+call_c-np.maximum(S-Kc,0),color="#d64541",lw=2,label=f"持股+卖 call@{Kc}（收 {call_c:.2f}）")
ax[0,1].set_title("② 备兑看涨：卖掉上涨空间换现金",fontsize=10)
ax[0,1].annotate(f"上涨封顶 +{Kc-S0+call_c:.1f}",xy=(205,Kc-S0+call_c),xytext=(-10,-18),textcoords="offset points",fontsize=8,color="#d64541")
# 领口
ax[1,0].plot(S,S-S0,color="#888",lw=1.2,label="裸持有股票")
collar=(S-S0)+np.maximum(Kp2-S,0)-put_p2+call_c2-np.maximum(S-Kc2,0)
ax[1,0].plot(S,collar,color="#7d3c98",lw=2,label=f"领口：买 put@{Kp2} 卖 call@{Kc2}")
ax[1,0].set_title(f"③ 领口：两端都封住，净成本 {(put_p2-call_c2)/S0*100:+.1f}%",fontsize=10)
# 成本-保护 权衡
ax[1,1].axis("off")
rows=[("裸持有","风险全暴露，无成本"),
      ("保护性 put","锁住下跌，但每月付 %.1f%% 保费"%(put_p/S0*100)),
      ("备兑 call","收 %.1f%% 现金，但上涨被封顶"%(call_c/S0*100)),
      ("领口","净支出 %+.1f%%，上下都封顶"%((put_p2-call_c2)/S0*100)),
      ("不对冲","今年 NVDA 最大回撤 -47.5%")]
ax[1,1].text(0,.95,"四种做法的取舍",fontsize=11,fontweight="bold",va="top")
for i,(a,b) in enumerate(rows):
    ax[1,1].text(0,.80-i*.15,f"· {a}",fontsize=9,va="top",color="#333")
    ax[1,1].text(.22,.80-i*.15,b,fontsize=9,va="top",color="#666")
for a in [ax[0,0],ax[0,1],ax[1,0]]:
    a.axhline(0,color="#333",lw=.7); a.set_xlabel("到期股价（美元）"); a.set_ylabel("每股盈亏"); a.grid(alpha=.25); a.legend(fontsize=8,loc="upper left")
fig.suptitle("英伟达四种对冲策略：同一只股票，四种风险形状",fontsize=12)
fig.tight_layout(); fig.savefig("out/06_hedge.png",dpi=140); plt.close(fig); print("06")

# ---------------- 图7: AI 行业 + 波动 ----------------
HARD=["NVDA","AMD","MU","ARM","TSM","AVGO","SMCI","ASML","INTC","TXN","QCOM"]
SOFT=["MSFT","GOOGL","META","AMZN","PLTR","CRWD","SNOW","ORCL","ADBE","NOW"]
allp={}
for f in glob.glob("data/univ/*.csv"):
    t=os.path.basename(f)[:-4]
    d=pd.read_csv(f,index_col=0,parse_dates=True).loc["2026-01-01":"2026-11-24"].dropna(subset=["Close"])
    if len(d)>150: allp[t]=d["Close"]
px=pd.DataFrame(allp).ffill()
hard=[t for t in HARD if t in px]; soft=[t for t in SOFT if t in px]
def basket(cols): return (1+px[cols].pct_change().mean(axis=1).fillna(0)).cumprod()*100
bh=basket(hard); bs_=basket(soft); ba=basket(list(px.columns))
nv=px["NVDA"]/px["NVDA"].iloc[0]*100
fig,ax=plt.subplots(3,1,figsize=(10,10),height_ratios=[2.2,1.3,1.3])
ax[0].plot(bh,color="#d64541",lw=1.8,label=f"算力硬件 {len(hard)} 只")
ax[0].plot(bs_,color="#2980b9",lw=1.8,label=f"AI 软件 {len(soft)} 只")
ax[0].plot(ba,color="#7f8c8d",lw=1.3,ls="--",label=f"全市场等权 {px.shape[1]} 只")
ax[0].plot(nv,color="#f39c12",lw=1.2,alpha=.9,label="英伟达")
ax[0].axhline(100,color="#aaa",lw=.7)
ax[0].set_title("2026：AI 硬件 vs 软件 vs 全市场（年初=100）",fontsize=11)
ax[0].legend(fontsize=8); ax[0].grid(alpha=.25)
rv=lambda s: s.pct_change().rolling(20).std()*np.sqrt(252)*100
ax[1].plot(rv(bh),color="#d64541",lw=1.4,label="算力硬件")
ax[1].plot(rv(bs_),color="#2980b9",lw=1.4,label="AI 软件")
ax[1].plot(rv(ba),color="#7f8c8d",lw=1.2,ls="--",label="全市场")
ax[1].set_title("滚动 20 日年化波动率（%）——「今年有多颠」",fontsize=10)
ax[1].legend(fontsize=8); ax[1].grid(alpha=.25)
# 持有波动的代价：每月买平值 put
idx=px.index; step=21; cost=[]; dates=[]; cum=0; pos=ba.values
for i in range(0,len(idx)-step,step):
    sub=ba.iloc[i:i+step+1]
    v=sub.pct_change().std()*np.sqrt(252)
    prem=0.4*min(max(v,0.20),1.2)*np.sqrt(step/252)   # 用已实现波动当 IV 近似
    cum+=prem*100; dates.append(idx[i+step]); cost.append(cum)
ax[2].plot(dates,cost,color="#8e44ad",lw=2,label="累计支付的保险费（占本金的 %）")
dd=(ba/ba.cummax()-1)*100
ax[2].fill_between(ba.index,dd.values,0,color="#c0392b",alpha=.25,label="组合回撤（%）")
ax[2].set_title("持有波动率的代价：滚动买保险 vs 实际回撤",fontsize=10)
ax[2].legend(fontsize=8); ax[2].grid(alpha=.25)
fig.tight_layout(); fig.savefig("out/07_ai_vol.png",dpi=140); plt.close(fig); print("07")
print("baskets: hard %.1f  soft %.1f  all %.1f  nvda %.1f"%(bh.iloc[-1],bs_.iloc[-1],ba.iloc[-1],nv.iloc[-1]))
