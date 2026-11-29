import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams["font.sans-serif"]=["Droid Sans Fallback","HYQiHei 40","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["figure.facecolor"]="white"
h=pd.read_csv("data/nvda.csv",index_col=0,parse_dates=True)
h=h[~h.index.duplicated()].loc[:"2026-11-23"]
row=pd.DataFrame({"Open":[159.10],"High":[159.92],"Low":[150.50],"Close":[155.38],"Volume":[386146264]},
                 index=[pd.Timestamp("2026-11-24")])
h=pd.concat([h[~h.index.isin(row.index)],row]).sort_index()
AH=151.88
w=h.tail(11); X={d.date():i for i,d in enumerate(w.index)}
fig,ax=plt.subplots(2,1,figsize=(10,8.6),height_ratios=[2.6,1])
for i,(dt,r) in enumerate(w.iterrows()):
    up=r["Close"]>=r["Open"]; c="#d64541" if up else "#2e9e5b"
    ax[0].add_patch(Rectangle((i-.3,min(r["Open"],r["Close"])),.6,max(abs(r["Close"]-r["Open"]),.08),color=c,zorder=2))
    ax[0].plot([i,i],[r["Low"],r["High"]],color=c,lw=1,zorder=2)
xs=X[pd.Timestamp("2026-11-24").date()]
ax[0].plot([xs,xs+.55],[w["Close"].iloc[-1],AH],color="#8e44ad",ls="--",lw=1.3,zorder=3)
ax[0].scatter([xs+.55],[AH],color="#8e44ad",s=50,zorder=5)
ax[0].text(xs+.62,AH-13.0,f"盘后 19:57 ET\n{AH:.2f}  -3.50%",fontsize=8,color="#8e44ad",ha="left",va="top")
ax[0].axhline(165.05,ls=":",lw=.8,color="#999")
ax[0].text(.1,165.8,"11/23 收盘 165.05",fontsize=7.5,color="#777")
def mark(date,txt,dy,color,dx=0):
    x=X[pd.Timestamp(date).date()]; y=w.loc[pd.Timestamp(date),"Close"]
    ax[0].annotate(txt,xy=(x,y),xytext=(dx,dy),textcoords="offset points",fontsize=8,color=color,
                   arrowprops=dict(arrowstyle="->",lw=.7,color=color))
mark("2026-11-20","11/20  -14.0%\n全年最低 124.50",-30,"#2e9e5b",14)
mark("2026-11-23","11/23  跳空 +31.5%",34,"#d64541",-6)
mark("2026-11-24","11/24  -5.9%\n高开低走",44,"#2e9e5b",22)
ax[0].set_xlim(-.8,len(w)+.9); ax[0].set_ylim(110,182)
ax[0].set_xticks(range(len(w))); ax[0].set_xticklabels([d.strftime("%m-%d") for d in w.index],rotation=45,fontsize=8)
ax[0].set_ylabel("美元"); ax[0].grid(alpha=.25,zorder=0)
ax[0].set_title("英伟达：最近 11 个交易日 + 此刻盘后（2026-11-25 08:57 北京）",fontsize=11)
chg=[-14.01,31.48,-5.86,-3.50]; lab=["11/20","11/23","11/24","盘后"]
cols=["#2e9e5b","#d64541","#2e9e5b","#2e9e5b"]
ax[1].bar(range(4),chg,color=cols,alpha=.85,width=.55)
for i,v in enumerate(chg):
    ax[1].text(i,v+(1.4 if v>0 else -3.0),f"{v:+.1f}%",ha="center",fontsize=9)
ax[1].axhline(0,color="#333",lw=.8); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(lab,fontsize=9)
ax[1].set_ylabel("涨跌幅 %"); ax[1].grid(axis="y",alpha=.25); ax[1].set_ylim(-22,38)
ax[1].set_title("这三天 + 盘后：累计 145.98 -> 151.88（+4.0%）",fontsize=10)
fig.tight_layout(); fig.savefig("out/08_live.png",dpi=140); print("saved")
