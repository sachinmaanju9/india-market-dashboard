import sys, pickle
sys.path.insert(0, "/home/claude/india-market-dashboard/scripts/research")
from momentum_backtest import *
pu, W, sym, IC, IO, dates = load()
r = pickle.load(open("/home/claude/research/results.pkl", "rb"))["sA"]["A: Top 12, monthly, full rebalance"]
pk = r["picks"]; pk = pk[pk["holdings"] != ""].reset_index(drop=True)
O, H, L, C = W["open"], W["high"], W["low"], W["close"]
# raw (unadjusted) prices for the check
rows = []
for k in range(len(pk) - 1):
    d0, d1 = pk.loc[k, "rebalance"], pk.loc[k + 1, "rebalance"]
    for i in pk.loc[k, "holdings"].split(","):
        o0, o1 = O.at[d0, i], O.at[d1, i]
        if np.isnan(o1):
            o1 = C[i].loc[:d1].dropna().iloc[-1]
        rows.append({"rebalance": d0, "isin": i, "symbol": sym.get(i), "ret": (o1 / o0 - 1) * 100,
                     "locked_up_at_buy": bool(np.isclose(O.at[d0, i], H.at[d0, i]) and np.isclose(H.at[d0, i], L.at[d0, i])),
                     "open_eq_high_at_buy": bool(np.isclose(O.at[d0, i], H.at[d0, i])),
                     "gap_up_pct": (O.at[d0, i] / C[i].loc[:d0].dropna().iloc[-2] - 1) * 100})
h = pd.DataFrame(rows)
nav = r["nav"].dropna()
navr = []
for k in range(len(pk) - 1):
    d0, d1 = pk.loc[k, "rebalance"], pk.loc[k + 1, "rebalance"]
    navr.append({"rebalance": d0, "equal_wt_picks": h[h.rebalance == d0]["ret"].mean(),
                 "nav_change": (nav.loc[:d1].iloc[-1] / nav.loc[:d0].iloc[-1] - 1) * 100})
nr = pd.DataFrame(navr)
print("monthly: avg equal-weight pick return %.2f%% vs NAV change %.2f%% (NAV is close-to-close, picks open-to-open)" %
      (nr.equal_wt_picks.mean(), nr.nav_change.mean()))
print("corr", round(nr.equal_wt_picks.corr(nr.nav_change), 3))
print("stock-months", len(h), "| locked at upper circuit on buy day:", int(h.locked_up_at_buy.sum()),
      "| opened at day's high:", int(h.open_eq_high_at_buy.sum()))
print("biggest stock-month returns:"); print(h.nlargest(12, "ret")[["rebalance", "symbol", "ret", "gap_up_pct"]].round(1).to_string())
print("worst:"); print(h.nsmallest(6, "ret")[["rebalance", "symbol", "ret"]].round(1).to_string())
# corporate actions touching held stock-months
acts = pd.concat([pd.read_csv("/home/claude/india-market-dashboard/data/prices/corporate_actions.csv", parse_dates=["ex_date"]),
                  pd.read_csv("/home/claude/india-market-dashboard/data/research/extra_actions.csv", parse_dates=["ex_date"])])
acts = acts[acts["status"].isin(["applied", "manual_apply"])]
hit = []
for k in range(len(pk) - 1):
    d0, d1 = pk.loc[k, "rebalance"], pk.loc[k + 1, "rebalance"]
    for i in pk.loc[k, "holdings"].split(","):
        a = acts[(acts["isin"] == i) & (acts["ex_date"] > d0) & (acts["ex_date"] <= d1)]
        for _, e in a.iterrows():
            hit.append({"symbol": sym.get(i), "ex_date": e.ex_date.date(), "factor": e.factor, "source": e.get("source"),
                        "month_ret": h[(h["rebalance"] == d0) & (h["isin"] == i)]["ret"].iloc[0]})
print("adjustments inside holding months:", len(hit)); print(pd.DataFrame(hit).round(1).to_string())
# contribution: drop the top 10 stock-months and recompute avg monthly pick return
top = h.nlargest(10, "ret").index
print("avg monthly equal-weight return: all %.2f%%, without 10 best stock-months %.2f%%" % (
    h.groupby("rebalance").ret.mean().mean(), h.drop(top).groupby("rebalance").ret.mean().mean()))
h.to_csv("/home/claude/research/holdings_months.csv", index=False)
