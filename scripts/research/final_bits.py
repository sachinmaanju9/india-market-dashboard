import sys, pickle
sys.path.insert(0, "/home/claude/india-market-dashboard/scripts/research")
from momentum_backtest import *
pu, W, sym, IC, IO, dates = load(); f = features(W, IC)
pu_month = {pd.Timestamp(k): set(g["isin"]) for k, g in pu.groupby("month_end")}
res = {}
for name, kw in [("Top 12 monthly", {}), ("Top 12 quarterly", {"every": 3})]:
    res[name] = simulate(Cfg(name, start="2022-11-01", **kw), f, W, pu_month, dates, IC)
r = res["Top 12 monthly"]
pk = r["picks"]; pk = pk[pk["holdings"] != ""]
rk = pu.set_index(["month_end", "isin"])["rank"]
ranks = [rk.get((pd.Timestamp(s), i)) for s, h in zip(pk["signal"], pk["holdings"]) for i in h.split(",")]
ranks = pd.Series(ranks).dropna()
print("holdings' liquidity rank in universe (1 = most traded): median", ranks.median(), "| share ranked 501-750 (microcap-ish):",
      round((ranks > 500).mean() * 100, 1), "% | top 250:", round((ranks <= 250).mean() * 100, 1), "%")
# SIP value over time (month-end)
rd = [d for d, _ in r["flows_pre"]]
ser = {"Top 12 monthly": r["values"].resample("ME").last(), "Top 12 quarterly": res["Top 12 quarterly"]["values"].resample("ME").last()}
for b in ["Nifty 50", "Nifty Smallcap 250", "Nifty Midcap150 Momentum 50", "Nifty200 Momentum 30"]:
    units = pd.Series(0.0, index=dates)
    for d in rd:
        p = IO[b].get(d)
        if p is None or np.isnan(p) or p <= 0:
            p = IC[b].get(d)
        units.loc[d:] += SIP / p
    ser[b] = (units * IC[b].ffill()).loc[rd[0]:].resample("ME").last()
inv = pd.Series(0.0, index=dates)
for d in rd:
    inv.loc[d:] += SIP
ser["Amount invested"] = inv.loc[rd[0]:].resample("ME").last()
curve = pd.DataFrame(ser) / 1e5
curve.to_csv("/home/claude/research/sip_curve.csv")
print(curve.round(1).iloc[::6].to_string()); print(curve.round(1).tail(1).to_string())
pk2 = pk.copy()
pk2["holdings"] = pk2["holdings"].map(lambda h: ", ".join(sym.get(i, i) for i in h.split(",")))
pk2.to_csv("/home/claude/research/picks_top12_monthly.csv", index=False)
