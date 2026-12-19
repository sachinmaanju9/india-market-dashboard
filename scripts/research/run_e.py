import sys
sys.path.insert(0, "/home/claude/india-market-dashboard/scripts/research")
from momentum_backtest import *
pu, W, sym, IC, IO, dates = load(); f = features(W, IC)
pu_month = {pd.Timestamp(k): set(g["isin"]) for k, g in pu.groupby("month_end")}
O, C, L = W["open"], f["C"], W["low"]
me = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max()
me = me[(me >= "2022-11-01") & (me < dates[-1])]
H = {"1M": 21, "3M": 63, "6M": 126, "12M": 252}
lists, rows = {}, []
for t in me:
    lst = screen(f, pu_month, t)
    lists[t] = lst
    pos = dates.get_loc(t)
    if pos + 1 >= len(dates):
        continue
    d0 = dates[pos + 1]
    univ = [i for i in pu_month.get(t, []) if i in C.columns]
    for rank, (i, r) in enumerate(lst.iterrows(), 1):
        o = O.at[d0, i]
        if np.isnan(o):
            continue
        row = {"signal": t, "symbol": sym.get(i), "isin": i, "rank": rank, "score": r["score"],
               "from_52w_high": (r["C"] / r["hi52"] - 1) * 100, "ret_6m": r["r6"] * 100}
        for k, n in H.items():
            if pos + n < len(dates):
                d1 = dates[pos + n]
                st = C.at[d1, i] / o - 1
                ni = IC["Nifty 50"].at[d1] / IO["Nifty 50"].at[d0] - 1
                av = (C.loc[d1, univ] / O.loc[d0, univ] - 1).mean()
                row[f"ret_{k}"] = st * 100
                row[f"vsNifty_{k}"] = (st - ni) * 100
                row[f"vsAvg_{k}"] = (st - av) * 100
                row[f"fell20_{k}"] = float(L[i].loc[d0:d1].min() / o - 1 <= -0.20)
        rows.append(row)
e = pd.DataFrame(rows)
# months on list (consecutive) and fresh entry
prev = {}
onlist = []
for t in me:
    cur = set(lists[t].index)
    for i in cur:
        prev[i] = prev.get(i, 0) + 1
    for i in list(prev):
        if i not in cur:
            del prev[i]
    onlist += [{"signal": t, "isin": i, "months_on_list": prev[i]} for i in cur]
e = e.merge(pd.DataFrame(onlist), on=["signal", "isin"], how="left")
e.to_csv("/home/claude/research/entry_study.csv", index=False)

def table(col, bins, labels):
    e["b"] = pd.cut(e[col], bins=bins, labels=labels, right=False)
    out = []
    for b, g in e.groupby("b", observed=True):
        x = {"bucket": f"{col}: {b}", "n (3M)": int(g["ret_3M"].notna().sum())}
        for k in ["1M", "3M", "6M", "12M"]:
            v = g[f"vsAvg_{k}"].dropna()
            x[f"{k} vs avg stock: median"] = v.median()
            x[f"{k} vs avg: mean"] = v.mean()
        x["3M % beat avg"] = (g["vsAvg_3M"].dropna() > 0).mean() * 100
        x["3M return 25th pct"] = g["ret_3M"].quantile(.25)
        x["3M return median"] = g["ret_3M"].median()
        x["3M return 75th pct"] = g["ret_3M"].quantile(.75)
        x["12M return median"] = g["ret_12M"].median()
        x["% fell 20%+ within 3M"] = g["fell20_3M"].mean() * 100
        out.append(x)
    return pd.DataFrame(out)
T = pd.concat([
    table("score", [0, 80, 90, 95, 98, 101], ["<80", "80-90", "90-95", "95-98", "98+"]),
    table("rank", [1, 13, 31, 61, 10000], ["1-12", "13-30", "31-60", "61+"]),
    table("from_52w_high", [-26, -15, -5, 0.01], ["15-25% below", "5-15% below", "within 5%"]),
    table("months_on_list", [1, 2, 4, 7, 100], ["new this month", "2-3 months", "4-6 months", "7+ months"]),
    table("ret_6m", [-100, 30, 60, 100, 10000], ["6M <30%", "6M 30-60%", "6M 60-100%", "6M >100%"]),
])
T.to_csv("/home/claude/research/entry_tables.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
print(T.round(1).to_string())
print("all list stocks:", len(e), "| baseline median 3M vs avg:", round(e["vsAvg_3M"].median(), 1))
