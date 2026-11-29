import json, time, sys
from curl_cffi import requests as creq
S=creq.Session(impersonate="chrome")
P1=int(time.mktime(time.strptime("2025-12-25","%Y-%m-%d")))
P2=int(time.mktime(time.strptime("2026-11-24","%Y-%m-%d")))
def get(sym):
    u=f"https://query2.finance.yahoo.com/v8/finance/chart/{sym}?period1={P1}&period2={P2}&interval=1d&events=div%2Csplits"
    r=S.get(u,timeout=20)
    return r.status_code, len(r.content), r
for s in ["NVDA","0700.HK","600519.SS"]:
    c,n,r=get(s); print(s,c,n,"bytes")
