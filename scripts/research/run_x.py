import sys, time, pickle
sys.path.insert(0, "/home/claude/india-market-dashboard/scripts/research")
from momentum_backtest import *
from momentum_exits import XCfg, simulate_x, screens_cache
t0 = time.time()
pu, W, sym, IC, IO, dates = load(); f = features(W, IC)
pu_month = {pd.Timestamp(k): set(g["isin"]) for k, g in pu.groupby("month_end")}
cache = screens_cache(f, pu_month, dates)
print("cache", len(cache), f"{time.time()-t0:.0f}s")
which = sys.argv[1] if len(sys.argv) > 1 else "check"
cfgs = [XCfg("Quarterly top 12 (no exit rule)"), XCfg("Monthly top 12 (no exit rule)", every=1)]
if which == "all":
    cfgs += [XCfg("Quarterly, score>=98 only, empty slots in cash", min_score=98),
             XCfg("Monthly, score>=98 only, empty slots in cash", every=1, min_score=98)]
    for rep in (False, True):
        tag = "replace" if rep else "cash"
        for p in (0.15, 0.20, 0.25):
            cfgs.append(XCfg(f"X1 trailing stop {int(p*100)}% -> {tag}", exit="trail", p=p, replace=rep))
        for p in (50, 100, 200):
            cfgs.append(XCfg(f"X2 below {p}-day avg -> {tag}", exit="ma", p=p, replace=rep))
        cfgs.append(XCfg(f"X3 falls off screen -> {tag}", exit="screen", replace=rep))
        for p in (25, 50):
            cfgs.append(XCfg(f"X4 rank worse than {p} -> {tag}", exit="rank", p=p, replace=rep))
        cfgs.append(XCfg(f"X4 score below 90 -> {tag}", exit="score", p=90, replace=rep))
        for p in (0.5, 1.0):
            cfgs.append(XCfg(f"X5 profit target +{int(p*100)}% -> {tag}", exit="target", p=p, replace=rep))
    cfgs += [XCfg("X6 all cash while Nifty 50 < 200-day", exit="mkt", p="Nifty 50"),
             XCfg("X6 all cash while Smallcap 250 < 200-day", exit="mkt", p="Nifty Smallcap 250")]
rows, store = [], {}
n50 = IC["Nifty 50"]
for c in cfgs:
    r = simulate_x(c, f, W, cache, dates, IC)
    s = summary(r, dates[-1], n50.loc[r["nav"].dropna().index[0]:])
    ex = r["exits"]
    s["exits"] = len(ex)
    if len(ex):
        aft, aftn = [], []
        for _, e in ex.iterrows():
            pos = dates.get_loc(e["date"])
            if pos + 63 < len(dates):
                d1 = dates[pos + 63]
                st = f["C"].at[d1, e["isin"]] / e["price"] - 1
                if np.isnan(st):
                    continue
                ni = n50.at[d1] / IO["Nifty 50"].at[e["date"]] - 1
                aft.append(st * 100); aftn.append((st - ni) * 100)
        if aft:
            s["after_exit_3m_avg"] = np.mean(aft)
            s["after_exit_3m_median"] = np.median(aft)
            s["after_exit_3m_vsNifty"] = np.mean(aftn)
            s["pct_exits_kept_falling"] = np.mean(np.array(aft) < 0) * 100
    rows.append({"strategy": c.name, **s}); store[c.name] = r
    print(f"{c.name:52s} {s['xirr_pre_tax']:6.1f} {s['xirr_after_tax']:6.1f} dd {s['max_drawdown']:6.1f} exits {s['exits']:4d}  {time.time()-t0:.0f}s", flush=True)
out = pd.DataFrame(rows)
out.to_csv(f"/home/claude/research/exits_{which}.csv", index=False)
pickle.dump(store, open(f"/home/claude/research/exits_{which}.pkl", "wb"))
