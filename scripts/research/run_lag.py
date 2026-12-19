import sys, pickle
sys.path.insert(0, "/home/claude/india-market-dashboard/scripts/research")
from momentum_backtest import *
pu, W, sym, IC, IO, dates = load(); f = features(W, IC)
pu_month = {pd.Timestamp(k): set(g["isin"]) for k, g in pu.groupby("month_end")}
rows = []
for name, kw in [("Top 12 monthly", {}), ("Top 20 monthly", {"n": 20}), ("Top 12 quarterly", {"every": 3}),
                 ("Top 20 buffer 40", {"n": 20, "buffer": 40}), ("Top 12 + Nifty 200-day switch", {"regime": True})]:
    for lag in range(1, 6):
        c = Cfg(name, start="2022-11-01", lag=lag, **kw)
        r = simulate(c, f, W, pu_month, dates, IC)
        s = summary(r, dates[-1])
        rows.append({"strategy": name, "trade_day": lag, "xirr_pre": s["xirr_pre_tax"], "xirr_post": s["xirr_after_tax"],
                     "max_dd": s["max_drawdown"], "ret_2025": s.get("ret_2025")})
d = pd.DataFrame(rows)
print(d.pivot(index="strategy", columns="trade_day", values="xirr_pre").round(1).to_string())
print(d.groupby("strategy")[["xirr_pre", "xirr_post", "max_dd"]].agg(["mean", "min", "max"]).round(1).to_string())
d.to_csv("/home/claude/research/lag.csv", index=False)
