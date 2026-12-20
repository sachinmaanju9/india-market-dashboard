import sys
sys.path.insert(0, "/home/claude/india-market-dashboard/scripts/research")
from momentum_backtest import *
from momentum_exits import XCfg, simulate_x, screens_cache
pu, W, sym, IC, IO, dates = load(); f = features(W, IC)
pu_month = {pd.Timestamp(k): set(g["isin"]) for k, g in pu.groupby("month_end")}
cache = screens_cache(f, pu_month, dates)
n50 = IC["Nifty 50"]
C = [("Quarterly top 12, no exit", {}),
     ("Daily: closed below 50-day -> replace", dict(exit="ma_daily", p=50, replace=True)),
     ("Daily: closed below 100-day -> replace", dict(exit="ma_daily", p=100, replace=True)),
     ("Daily: closed below 50-day -> cash", dict(exit="ma_daily", p=50)),
     ("Daily: closed below 100-day -> cash", dict(exit="ma_daily", p=100)),
     ("Month-end: below 50-day -> replace", dict(exit="ma", p=50, replace=True)),
     ("Month-end: below 100-day -> replace", dict(exit="ma", p=100, replace=True)),
     ("Month-end: below 100-day -> cash", dict(exit="ma", p=100))]
rows, exstat = [], []
for name, kw in C:
    for lag in range(1, 6):
        r = simulate_x(XCfg(name, lag=lag, **kw), f, W, cache, dates, IC)
        s = summary(r, dates[-1])
        ex = r["exits"]
        after = []
        for _, e in ex.iterrows():
            pos = dates.get_loc(e["date"])
            if pos + 63 < len(dates):
                st = f["C"].at[dates[pos + 63], e["isin"]] / e["price"] - 1
                if not np.isnan(st):
                    after.append((st - (n50.iloc[pos + 63] / IO["Nifty 50"].iloc[pos] - 1)) * 100)
        # quick re-buys: stock sold and bought back within 21 sessions (whipsaw)
        rows.append({"strategy": name, "trade_day": lag, "xirr_pre": s["xirr_pre_tax"], "xirr_post": s["xirr_after_tax"],
                     "max_dd": s["max_drawdown"], "worst_12m": s["worst_12m"], "pct_12m_neg": s["pct_12m_negative"],
                     "ret_2025": s["ret_2025"], "turnover": s["turnover_x_per_year"], "exits_per_year": len(ex) / 4.05,
                     "sold_next3m_vsNifty": np.mean(after) if after else np.nan})
d = pd.DataFrame(rows); d.to_csv("/home/claude/research/ma_daily.csv", index=False)
pd.set_option("display.width", 250)
print(d.pivot(index="strategy", columns="trade_day", values="xirr_post").round(1).to_string())
print(d.groupby("strategy").mean(numeric_only=True).drop(columns="trade_day").round(1).sort_values("xirr_post", ascending=False).to_string())
print(d.groupby("strategy")[["xirr_post", "max_dd"]].agg(["min", "max"]).round(1).to_string())
