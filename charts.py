import numpy as np, pandas as pd, json, glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams["font.sans-serif"]=["Droid Sans Fallback","HYQiHei 40","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False
plt.rcParams["figure.facecolor"]="white"; plt.rcParams["axes.facecolor"]="#fafafa"
os.makedirs("out",exist_ok=True)
def finish(fig,name):
    fig.tight_layout(); p=f"out/{name}.png"; fig.savefig(p,dpi=140); plt.close(fig); print(p)

# ---------- 图1: 97 只股票 2026 年收益排行 ----------
rows=[]
for f in glob.glob("data/univ/*.csv"):
    t=os.path.basename(f)[:-4]
    d=pd.read_csv(f,index_col=0,parse_dates=True)
    d=d.loc["2026-01-01":"2026-11-24"].dropna(subset=["Close"])
    if len(d)>150: rows.append((t,(d["Close"].iloc[-1]/d["Close"].iloc[0]-1)*100))
df=pd.DataFrame(rows,columns=["t","r"]).sort_values("r")
top=pd.concat([df.head(10),df.tail(10)])
nv=df[df.t=="NVDA"]
labels=list(top["t"])+["NVDA"]
vals=list(top["r"])+list(nv["r"])
fig,ax=plt.subplots(figsize=(9,7))
cols=["#d64541" if v>0 else "#2e9e5b" for v in top["r"]]
for y,(t,v) in enumerate(zip(labels,vals)):
    c="#1f6fd0" if t=="NVDA" else (cols[y] if y<len(cols) else "#888")
    ax.barh(y,v,color=c,alpha=.85)
    ax.text(v+(1.5 if v>=0 else -1.5),y,f"{v:+.0f}%",va="center",ha="left" if v>=0 else "right",fontsize=8)
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
ax.axhline(19.5,ls=":",color="#aaa")
ax.axvline(0,color="#333",lw=.8); ax.set_xlabel("2026 年至今涨跌幅 %")
ax.set_title("2026 全球 97 只知名股票：最好 10 / 最差 10 / NVDA",fontsize=11)
ax.grid(axis="x",alpha=.25); ax.set_xlim(df["r"].min()-12,df["r"].max()+12)
finish(fig,"01_rank")

# ---------- 图2: NVDA 11/20 崩盘 + 11/23 跳空 ----------
h=pd.read_csv("data/nvda.csv",index_col=0,parse_dates=True)
w=h.loc["2026-11-10":"2026-11-24"]
fig,ax=plt.subplots(2,1,figsize=(9,7),height_ratios=[3,1],sharex=True)
for i,(dt,row) in enumerate(w.iterrows()):
    up=row["Close"]>=row["Open"]; c="#e74c3c" if up else "#27ae60"
    ax[0].add_patch(Rectangle((i-.32,min(row["Open"],row["Close"])),.64,
                    abs(row["Close"]-row["Open"]) or .05,color=c))
    ax[0].plot([i,i],[row["Low"],row["High"]],color=c,lw=.9)
    ax[1].bar(i,row["Volume"]/1e6,color=c,alpha=.6,width=.65)
ax[0].axhline(125.53,ls="--",lw=.7,color="#666")
ax[0].annotate("11/20 单日 -14%\n收 125.53（全年最低）",xy=(w.index.get_loc(pd.Timestamp("2026-11-20")),125.5),
    xytext=(-10,-55),textcoords="offset points",fontsize=8,ha="center",
    arrowprops=dict(arrowstyle="->",lw=.8))
ax[0].annotate("11/23 跳空高开 167\n收 165.05  +31.5%",xy=(w.index.get_loc(pd.Timestamp("2026-11-23")),165),
    xytext=(-45,25),textcoords="offset points",fontsize=8,ha="center",
    arrowprops=dict(arrowstyle="->",lw=.8))
ax[0].set_title("英伟达：两天的崩盘与跳空（日线）",fontsize=11); ax[0].grid(alpha=.25)
ax[1].set_ylabel("成交量(百万)"); ax[1].grid(alpha=.25)
ax[1].set_xticks(range(len(w))); ax[1].set_xticklabels([d.strftime("%m-%d") for d in w.index],rotation=45,fontsize=8)
finish(fig,"02_nvda_gap")

# ---------- 图3: 同一组 10 笔交易，不同杠杆 ----------
z=np.load("data/fx3.npz",allow_pickle=True)
C=z["C"]; idx=pd.DatetimeIndex(z["idx"]); pairs=[str(p) for p in z["pairs"]]
trades=[("NZDUSD=X",1,"2026-01-12","2026-01-30"),("USDJPY=X",1,"2026-01-30","2026-02-09"),
 ("USDJPY=X",-1,"2026-02-09","2026-02-16"),("USDJPY=X",1,"2026-02-16","2026-03-12"),
 ("AUDUSD=X",-1,"2026-03-12","2026-03-31"),("AUDUSD=X",1,"2026-03-31","2026-05-12"),
 ("NZDUSD=X",-1,"2026-05-12","2026-06-29"),("NZDUSD=X",1,"2026-06-29","2026-08-24"),
 ("NZDUSD=X",-1,"2026-08-24","2026-10-29"),("AUDUSD=X",-1,"2026-10-29","2026-11-24")]
fig,ax=plt.subplots(figsize=(9,6.2))
for L,col in [(10,"#2980b9"),(20,"#16a085"),(30,"#e67e22"),(50,"#c0392b")]:
    eq=[20000.0]; dates=[idx[0]]
    for sym,sd,d0,d1 in trades:
        i0=idx.get_loc(pd.Timestamp(d0)); i1=idx.get_loc(pd.Timestamp(d1)); m=pairs.index(sym)
        base=eq[-1]
        p0=C[m,i0]
        for t in range(i0,i1+1):
            eq.append(base*(1+L*(C[m,t]/p0-1)*sd)); dates.append(idx[t])
    ax.plot(dates,eq,color=col,lw=1.6,label=f"{L} 倍杠杆 → {eq[-1]:,.0f} 元")
ax.set_yscale("log"); ax.set_ylabel("账户权益（元，对数）")
ax.set_title("同样的 10 笔外汇交易，杠杆不同，结局差 5 个数量级",fontsize=11)
ax.legend(fontsize=9,loc="upper left"); ax.grid(alpha=.25,which="both")
finish(fig,"03_leverage")

# ---------- 图4: 期权盈亏图 ----------
S=np.linspace(110,220,400); K=165.0; prem=10.1
fig,ax=plt.subplots(figsize=(9,6))
ax.plot(S,np.maximum(S-K,0)-prem,color="#c0392b",lw=2,label="买入 call（付 10.1）")
ax.plot(S,np.maximum(K-S,0)-prem,color="#2980b9",lw=2,label="买入 put（付 10.1）")
ax.plot(S,prem-np.maximum(S-K,0),color="#c0392b",lw=1.2,ls="--",alpha=.6,label="卖出 call（收 10.1）")
ax.plot(S,prem-np.maximum(K-S,0),color="#2980b9",lw=1.2,ls="--",alpha=.6,label="卖出 put（收 10.1）")
ax.axhline(0,color="#333",lw=.8); ax.axvline(K,color="#999",ls=":",lw=1)
ax.axvline(K+prem,color="#999",ls=":",lw=.7); ax.axvline(K-prem,color="#999",ls=":",lw=.7)
ax.annotate("盈亏平衡\n175.1",xy=(K+prem,0),xytext=(30,42),textcoords="offset points",fontsize=8)
ax.annotate("盈亏平衡\n154.9",xy=(K-prem,0),xytext=(-70,42),textcoords="offset points",fontsize=8)
ax.annotate("行权价 165",xy=(K,-20),fontsize=8,ha="center",color="#666")
ax.set_ylim(-25,35); ax.set_xlabel("到期时股价（美元）"); ax.set_ylabel("每股盈亏（美元）")
ax.set_title("英伟达 1 个月期权：四种身份的盈亏曲线",fontsize=11)
ax.legend(fontsize=9); ax.grid(alpha=.25)
finish(fig,"04_option_payoff")

# ---------- 图5: 强平距离 vs 杠杆 ----------
L=np.linspace(1,100,400)
fig,ax=plt.subplots(figsize=(9,6))
ax.plot(L,50/L,color="#c0392b",lw=2,label="强平前可承受的逆向波动（保证金 50% 强平线）")
for lv,lab,col in [(2,"股票融资 2×","#3498db"),(10,"商品期货 ~10×","#f39c12"),
                   (30,"英/欧/澳外汇 30×","#27ae60"),(50,"美国外汇 50×","#8e44ad")]:
    ax.plot([lv],[50/lv],"o",color=col,ms=9)
    ax.annotate(f"{lab}\n{50/lv:.1f}%",xy=(lv,50/lv),xytext=(6,14),textcoords="offset points",fontsize=8,color=col)
ax.axhline(1.5,ls="--",lw=1,color="#555"); ax.text(62,1.7,"美股日均波动 ≈1.5%",fontsize=8,color="#555")
ax.axhline(0.5,ls="--",lw=1,color="#777"); ax.text(62,0.62,"外汇主要货币对日均 ≈0.5%",fontsize=8,color="#777")
ax.set_yscale("log"); ax.set_xlabel("杠杆倍数"); ax.set_ylabel("可承受逆向波动 %（对数）")
ax.set_title("杠杆越高，市场留给你的容错越小",fontsize=11); ax.grid(alpha=.25,which="both")
ax.legend(fontsize=8,loc="center right",framealpha=.95); ax.set_xlim(0,100)
finish(fig,"05_liquidation")
