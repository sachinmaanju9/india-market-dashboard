import sys
sys.path.insert(0, "/home/claude/india-market-dashboard/scripts/research")
from momentum_backtest import *
from momentum_exits import XCfg, simulate_x, screens_cache
pu, W, sym, IC, IO, dates = load(); f = features(W, IC)
pu_month = {pd.Timestamp(k): set(g["isin"]) for k, g in pu.groupby("month_end")}
cache = screens_cache(f, pu_month, dates)
C = [("Quarterly top 12, no exit", {}),
     ("Monthly top 12, no exit", dict(every=1)),
     ("Q: below 100-day avg -> replace", dict(exit="ma", p=100, replace=True)),
     ("Q: below 100-day avg -> cash", dict(exit="ma", p=100)),
     ("Q: below 50-day avg -> cash", dict(exit="ma", p=50)),
     ("Q: rank worse than 25 -> replace", dict(exit="rank", p=25, replace=True)),
     ("Q: cash while Smallcap 250 < 200-day", dict(exit="mkt", p="Nifty Smallcap 250")),
     ("M: cash while Smallcap 250 < 200-day", dict(every=1, exit="mkt", p="Nifty Smallcap 250")),
     ("M: cash while Nifty 50 < 200-day", dict(every=1, exit="mkt", p="Nifty 50")),
     ("M: trailing stop 25% -> cash", dict(every=1, exit="trail", p=0.25)),
     ("M: score>=98, empty slots cash", dict(every=1, min_score=98))]
rows = []
for name, kw in C:
    for lag in range(1, 6):
        r = simulate_x(XCfg(name, lag=lag, **kw), f, W, cache, dates, IC)
        s = summary(r, dates[-1])
        rows.append({"strategy": name, "trade_day": lag, "xirr_pre": s["xirr_pre_tax"], "xirr_post": s["xirr_after_tax"],
                     "max_dd": s["max_drawdown"], "worst_12m": s["worst_12m"], "pct_12m_neg": s["pct_12m_negative"],
                     "ret_2025": s["ret_2025"]})
d = pd.DataFrame(rows); d.to_csv("/home/claude/research/exits_lag.csv", index=False)
pd.set_option("display.width", 250)
print(d.pivot(index="strategy", columns="trade_day", values="xirr_post").round(1).to_string())
print(d.groupby("strategy")[["xirr_pre", "xirr_post", "max_dd", "worst_12m", "pct_12m_neg", "ret_2025"]].mean().round(1).sort_values("xirr_post", ascending=False).to_string())
print(d.groupby("strategy")[["xirr_post", "max_dd", "worst_12m"]].agg(["min", "max"]).round(1).to_string())
