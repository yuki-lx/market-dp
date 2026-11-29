import yfinance as yf, pandas as pd, time, os, json
import curl_cffi.requests as rq
BYTES=[0]
_o=rq.Session.request
def _p(self,*a,**k):
    r=_o(self,*a,**k); BYTES[0]+=len(r.content); return r
rq.Session.request=_p
US="NVDA AMD AVGO MU TSLA AAPL MSFT GOOGL AMZN META NFLX PLTR COIN MSTR SMCI HOOD SOFI UBER ABNB SHOP SNOW CRWD PANW ARM TSM ASML ORCL CRM ADBE INTC QCOM TXN BA CAT XOM CVX JPM GS MS BAC V MA PYPL DIS NKE SBUX KO PEP WMT COST HD LOW MCD PFE MRK LLY UNH JNJ ABBV TMO BABA PDD JD NIO XPEV LI TCOM".split()
HK="0700.HK 9988.HK 3690.HK 1810.HK 9618.HK 0388.HK 1299.HK 2318.HK 0981.HK 1024.HK".split()
CN="600519.SS 300750.SZ 002594.SZ 601318.SS 000858.SZ 601899.SS 688981.SS 002415.SZ".split()
JP="7203.T 9984.T 6758.T 6861.T 8306.T".split()
EU="ASML.AS MC.PA SAP.DE SIE.DE NESN.SW".split()
OT="005930.KS 2330.TW".split()
UNI=US+HK+CN+JP+EU+OT
print("universe",len(UNI))
os.makedirs("data/univ",exist_ok=True)
got=[]
for i in range(0,len(UNI),25):
    ch=UNI[i:i+25]
    try:
        d=yf.download(ch,period="2y",interval="1d",group_by="ticker",auto_adjust=True,progress=False,threads=8)
    except Exception as e:
        print("chunk fail",i,type(e).__name__); continue
    for t in ch:
        try:
            df=d[t].dropna(subset=["Close"])
            if len(df)>150:
                df.to_csv(f"data/univ/{t}.csv"); got.append(t)
        except Exception: pass
    print(f"chunk {i} done, ok={len(got)}, traffic={BYTES[0]/1e6:.2f}MB",flush=True)
    time.sleep(1)
print("TOTAL",len(got),"traffic %.2f MB"%(BYTES[0]/1e6))
json.dump(got,open("data/univ/list.json","w"))
