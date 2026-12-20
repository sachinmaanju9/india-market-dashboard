import sys, pickle
sys.path.insert(0, "/home/claude/india-market-dashboard/scripts/research")
from momentum_backtest import *
pu, W, sym, IC, IO, dates = load(); f = features(W, IC)
pu_month = {pd.Timestamp(k): set(g["isin"]) for k, g in pu.groupby("month_end")}
C, O = f["C"], W["open"]
m = pd.read_csv("data/universe/master.csv").set_index("isin")
ind = m["nse_industry"].to_dict() if "nse_industry" in m else {}
fin = m["basic_industry"].to_dict() if "basic_industry" in m else {}
me = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max()
me = me[(me >= "2022-11-01") & (me < dates[-1])]
rows = []
for t in me:
    lst = screen(f, pu_month, t)
    univ = [i for i in pu_month[t] if i in C.columns]
    d = pd.DataFrame({"liq": f["liq"].loc[t, univ], "hist": f["hist"].loc[t, univ]})
    univ = d[(d["liq"] >= 3) & (d["hist"] >= 253)].index
    pos = dates.get_loc(t)
    if pos + 22 >= len(dates):
        continue
    d0, d1 = dates[pos + 1], dates[pos + 22]
    fr = (C.loc[d1, univ] / O.loc[d0, univ] - 1) * 100
    top = [i for i in lst.index[:12] if i in fr.index]
    # momentum spread: score decile 10 vs avg, using all eligible stocks' scores
    r6, r12, vol = f["r6"].loc[t, univ], f["r12"].loc[t, univ], f["vol"].loc[t, univ]
    a, b = r6 / vol, r12 / vol
    z = ((a - a.mean()) / a.std() + (b - b.mean()) / b.std()) / 2
    dec = pd.qcut(z.rank(method="first"), 10, labels=False)
    p3 = (C.loc[dates[min(pos + 63, len(dates) - 1)], univ] / O.loc[d0, univ] - 1) * 100
    rows.append({"month": t.to_period("M"), "n_univ": len(univ),
                 "dispersion_1m": fr.std(), "pct_beat_nifty_1m": (fr > (IC["Nifty 50"].at[d1] / IO["Nifty 50"].at[d0] - 1) * 100).mean() * 100,
                 "eqwt_univ_1m": fr.mean(), "nifty_1m": (IC["Nifty 50"].at[d1] / IO["Nifty 50"].at[d0] - 1) * 100,
                 "top12_1m": fr[top].mean(),
                 "top_decile_minus_avg_1m": fr[dec == 9].mean() - fr.mean(),
                 "bottom_decile_minus_avg_1m": fr[dec == 0].mean() - fr.mean(),
                 "top12_industries": ";".join(str(ind.get(i, "?")) for i in top),
                 "top12_labels": ";".join(str(fin.get(i, "?")) for i in top),
                 "top12_symbols": ";".join(sym.get(i, i) for i in top),
                 "top12_median_liq_rank": pu[(pu["month_end"] == t) & pu["isin"].isin(top)]["rank"].median()})
x = pd.DataFrame(rows)
x["year"] = x["month"].dt.year
x["half"] = x["month"].dt.year.astype(str) + "H" + ((x["month"].dt.month > 6) + 1).astype(str)
pd.set_option("display.width", 250)
print(x.groupby("half")[["dispersion_1m", "pct_beat_nifty_1m", "eqwt_univ_1m", "nifty_1m", "top12_1m",
                         "top_decile_minus_avg_1m", "bottom_decile_minus_avg_1m", "top12_median_liq_rank"]].mean().round(2).to_string())
# industries of holdings by period
def mix(col, period):
    s = x[x.half.isin(period)][col].str.split(";").explode()
    return (s.value_counts(normalize=True) * 100).round(0).head(7).to_dict()
for per in (["2023H1", "2023H2", "2024H1", "2024H2"], ["2025H1", "2025H2"], ["2026H1", "2026H2"]):
    print(per[0], "-", per[-1], "NSE industry mix:", mix("top12_industries", per))
    print("   labels:", mix("top12_labels", per))
x.to_csv("/home/claude/research/why2026.csv", index=False)
# 2026 contributors
hm = pd.read_csv("/home/claude/research/holdings_months.csv", parse_dates=["rebalance"])
h26 = hm[hm.rebalance >= "2025-12-01"]
c = h26.groupby("symbol")["ret"].agg(["size", "sum"]).sort_values("sum", ascending=False)
c["share_of_total"] = c["sum"] / c["sum"].sum() * 100
print("Dec-25..Dec-26 contributors (sum of monthly % returns ÷ 12 ≈ portfolio pts):"); print((c.head(12)).round(1).to_string())
print("total portfolio pts approx", round(h26.groupby("rebalance").ret.mean().sum(), 1), "| stocks used:", h26.symbol.nunique())
