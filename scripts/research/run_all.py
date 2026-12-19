import sys, time, pickle
sys.path.insert(0, "/home/claude/india-market-dashboard/scripts/research")
from momentum_backtest import *
t0 = time.time()
pu, W, sym, IC, IO, dates = load()
f = features(W, IC)
pu_month = {pd.Timestamp(k): set(g["isin"]) for k, g in pu.groupby("month_end")}
END = dates[-1]
BENCH = ["Nifty 50", "Nifty 500", "Nifty Midcap 150", "Nifty Smallcap 250", "Nifty200 Momentum 30",
         "Nifty Midcap150 Momentum 50", "Nifty500 Momentum 50"]

def run(cfgs, start, label):
    rows, store = [], {}
    nn = None
    for c in cfgs:
        c.start = start
        r = simulate(c, f, W, pu_month, dates, IC)
        nn = IC["Nifty 50"].loc[r["nav"].dropna().index[0]:]
        s = summary(r, END, nn); s = {"strategy": c.name, **s}
        rows.append(s); store[c.name] = r
        print(f"  {c.name}: xirr {s['xirr_pre_tax']:.1f} / {s['xirr_after_tax']:.1f}  {time.time()-t0:.0f}s")
    reb = list(store[cfgs[0].name]["flows_pre"])
    rdates = [d for d, _ in reb]
    for b in BENCH:
        s0 = IC[b].dropna()
        if s0.index[0] > rdates[0]:
            continue
        r = index_sip(b, IC, IO, rdates)
        r["nav"] = s0.loc[rdates[0]:]
        r["traded"] = 0; r["values"] = r["nav"]
        s = summary(r, END, nn); s = {"strategy": "Index SIP: " + b, **s}
        s["turnover_x_per_year"] = 0
        rows.append(s)
    return pd.DataFrame(rows), store

print("loaded", f"{time.time()-t0:.0f}s")
main_cfgs = [Cfg("A: Top 12, monthly, full rebalance")]
var_cfgs = [Cfg("Top 12, monthly"), Cfg("Top 20, monthly", n=20), Cfg("Top 30, monthly", n=30),
            Cfg("Top 12, quarterly", every=3), Cfg("Top 20, quarterly", n=20, every=3),
            Cfg("Top 12, buffer (keep while rank <= 24)", buffer=24), Cfg("Top 20, buffer (keep while rank <= 40)", n=20, buffer=40),
            Cfg("Top 12, score skips latest month", skip=True),
            Cfg("Top 12, cash when Nifty < 200-day avg", regime=True),
            Cfg("Top 20, buffer 40 + cash when Nifty < 200-day", n=20, buffer=40, regime=True)]
print("A + benchmarks from Dec-2022")
A, sA = run(main_cfgs, "2022-11-01", "A")
print("common start May-2023 (Nifty500 Momentum 50 available)")
A2, _ = run([Cfg("A: Top 12, monthly, full rebalance")], "2023-04-01", "A2")
print("variants")
D, sD = run(var_cfgs, "2022-11-01", "D")
pickle.dump({"A": A, "A2": A2, "D": D, "sA": sA, "sD": sD}, open("/home/claude/research/results.pkl", "wb"))
print(f"done {time.time()-t0:.0f}s")
