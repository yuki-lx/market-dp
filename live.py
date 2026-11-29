import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams["font.sans-serif"]=["Droid Sans Fallback","HYQiHei 40","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["figure.facecolor"]="white"
h=pd.read_csv("data/nvda.csv",index_col=0,parse_dates=True)
h=h[~h.index.duplicated()].loc[: "2026-11-23"]
# 2026-11-24 实时行情（腾讯/新浪）
row=pd.DataFrame({"Open":[159.10],"High":[159.92],"Low":[150.50],"Close":[155.38],"Volume":[386146264]},
                 index=[pd.Timestamp("2026-11-24")])
h=pd.concat([h[~h.index.isin(row.index)],row]).sort_index()
AH=151.88; AH_T="11/24 19:57 ET 盘后"
w=h.tail(11)
fig,ax=plt.subplots(2,1,figsize=(10,8.4),height_ratios=[2.6,1])
for i,(dt,r) in enumerate(w.iterrows()):
    up=r["Close"]>=r["Open"]; c="#d64541" if up else "#2e9e5b"
    ax[0].add_patch(Rectangle((i-.3,min(r["Open"],r["Close"])),.6,abs(r["Close"]-r["Open"]) or .1,color=c))
    ax[0].plot([i,i],[r["Low"],r["High"]],color=c,lw=1)
x=len(w)-1
ax[0].plot([x,x+.55],[w["Close"].iloc[-1],AH],color="#8e44ad",ls="--",lw=1.2)
ax[0].scatter([x+.55],[AH],color="#8e44ad",s=45,zorder=5)
ax[0].annotate(f"{AH_T}\n{AH:.2f}  -3.50%",xy=(x+.55,AH),xytext=(12,-30),textcoords="offset points",fontsize=8,color="#8e44ad")
ax[0].axhline(165.05,ls=":",lw=.8,color="#999")
ax[0].text(.2,165.6,"11/23 收盘 165.05",fontsize=7.5,color="#777")
ax[0].annotate("11/20  -14.0%\n(全年最低 124.50)",xy=(1,125),xytext=(28,-6),textcoords="offset points",fontsize=8,color="#2e9e5b",
               arrowprops=dict(arrowstyle="->",lw=.7,color="#2e9e5b"))
ax[0].annotate("11/23  跳空 +31.5%",xy=(2,166),xytext=(10,26),textcoords="offset points",fontsize=8,color="#d64541",
               arrowprops=dict(arrowstyle="->",lw=.7,color="#d64541"))
ax[0].annotate("11/24  -5.9%\n高开低走",xy=(3,152),xytext=(18,-34),textcoords="offset points",fontsize=8,color="#2e9e5b",
               arrowprops=dict(arrowstyle="->",lw=.7,color="#2e9e5b"))
ax[0].set_xlim(-.8,len(w)+.6); ax[0].set_ylim(118,180)
ax[0].set_xticks(range(len(w))); ax[0].set_xticklabels([d.strftime("%m-%d") for d in w.index],rotation=45,fontsize=8)
ax[0].set_ylabel("美元"); ax[0].grid(alpha=.25)
ax[0].set_title("英伟达：最近 11 个交易日 + 此刻盘后（2026-11-25 08:57 北京）",fontsize=11)
chg=[-14.01,31.48,-5.86,-3.50]; lab=["11/20\n-14.0%","11/23\n+31.5%","11/24\n-5.9%","盘后\n-3.5%"]
cols=["#2e9e5b","#d64541","#2e9e5b","#2e9e5b"]
b=ax[1].bar(range(4),chg,color=cols,alpha=.85,width=.55)
for i,v in enumerate(chg):
    ax[1].text(i,v+(1.2 if v>0 else -2.6),f"{v:+.1f}%",ha="center",fontsize=9)
ax[1].axhline(0,color="#333",lw=.8); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(lab,fontsize=8)
ax[1].set_ylabel("涨跌幅 %"); ax[1].grid(axis="y",alpha=.25); ax[1].set_ylim(-22,38)
ax[1].set_title("这三天 + 盘后：单日涨跌（累计 145.98 → 151.88，+4.0%）",fontsize=10)
fig.tight_layout(); fig.savefig("out/08_live.png",dpi=140)
print("saved")
c=h["Close"]
print("11/19 %.2f 11/20 %.2f 11/23 %.2f 11/24 %.2f 盘后 %.2f"%(c.loc["2026-11-19"],c.loc["2026-11-20"],c.loc["2026-11-23"],c.loc["2026-11-24"],AH))
print("三日净变 %.2f%%  含盘后 %.2f%%"%((c.loc["2026-11-24"]/c.loc["2026-11-19"]-1)*100,(AH/c.loc["2026-11-19"]-1)*100))
