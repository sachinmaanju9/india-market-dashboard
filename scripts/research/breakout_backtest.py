"""Back-test of the 'Breakout - setting up' screen and candidate add-on filters.
Universe: today's 835 active stocks (survivorship bias: stocks that dropped out are missing).
Signal date t uses data up to and including t; outcomes measured from t's close."""
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

REPO = Path("/home/claude/india-market-dashboard")
sys.path.insert(0, str(REPO))
import os  # noqa: E402
os.chdir(REPO)
from app_lib.prices import load_adjusted  # noqa: E402
from app_lib.sector import load_closes  # noqa: E402

OUT = Path("/home/claude/research")
t0 = time.time()
m = pd.read_csv("data/universe/master.csv")
isins = m.loc[m["status"] == "active", "isin"].tolist()
px = load_adjusted(isins)
print("prices", px.shape, f"{time.time()-t0:.0f}s")

W = {c: px.pivot(index="date", columns="isin", values=c).sort_index() for c in
     ["close", "high", "low", "volume", "value"]}
dates = W["close"].index
nifty = load_closes()["Nifty 50"].reindex(dates).ffill()
C, H, L, V = W["close"], W["high"], W["low"], W["volume"]
print("wide", C.shape)

# ---------------- features (all use data up to t)
hist = C.notna().cumsum()
liq = (W["value"].rolling(20, min_periods=15).median() / 1e7 >= 3) & (hist >= 252)
sma50, sma200 = C.rolling(50).mean(), C.rolling(200).mean()
mid, sd = C.rolling(20).mean(), C.rolling(20).std()
bbw = 4 * sd / mid
# percentile of today's width within its own last 252 days (share of days narrower than today)
A = bbw.values
pct = np.full(A.shape, np.nan)
win = sliding_window_view(A, 252, axis=0)            # (T-251, N, 252)
for j0 in range(0, A.shape[1], 100):
    w = win[:, j0:j0 + 100, :]
    cur = w[:, :, -1:]
    valid = ~np.isnan(w)
    cnt = valid.sum(axis=2)
    less = (w < cur).sum(axis=2)
    p = np.where(cnt >= 120, less / np.maximum(cnt, 1) * 100, np.nan)
    p[np.isnan(cur[:, :, 0])] = np.nan
    pct[251:, j0:j0 + 100] = p
pct = pd.DataFrame(pct, index=dates, columns=C.columns)
hi50 = C.rolling(50).max()
hi52 = H.rolling(252, min_periods=200).max()
vavg50 = V.rolling(50).mean()
vavg10 = V.rolling(10).mean()
down_heavy = (C < C.shift()) & (V > V.shift().rolling(50).mean())
dist25 = down_heavy.rolling(25).sum()
ret63 = C / C.shift(63) - 1
n63 = nifty / nifty.shift(63) - 1
rng25 = C.rolling(25).max() / C.rolling(25).min() - 1
prior_run = C.shift(25) / C.shift(25 + 63) - 1        # 3-month return BEFORE the last 25 sessions (the run into the base)

squeeze = pct <= 20
near5 = C >= 0.95 * hi50
up200 = C > sma200
base = liq & squeeze & up200
current = base & near5
F = {
    "V": vavg10 < vavg50,                               # volume dried up
    "D": dist25 <= 3,                                   # few heavy-volume down days
    "T": sma50 > sma50.shift(21),                       # 50-day average still rising
    "R": ret63.gt(n63, axis=0),                         # beating Nifty over 3 months
    "L": rng25 <= 0.12,                                 # 5 weeks within a 12% range
    "H": C >= 0.85 * hi52,                              # within 15% of 52-week high
}
print("dist25 median among current setups:", float(dist25[current].stack().median()))

# ---------------- outcomes from t's close
fwd = {}
fwdu = {}
for k in (21, 63):
    raw = (C.shift(-k) / C - 1) * 100
    fwd[k] = raw.sub((nifty.shift(-k) / nifty - 1) * 100, axis=0)
    fwdu[k] = raw.sub(raw.where(liq).mean(axis=1), axis=0)       # vs the average liquid stock that day
low63 = L[::-1].rolling(63, min_periods=63).min()[::-1].shift(-1)
dd10 = (low63 / C - 1) <= -0.10
# breakout within 21 sessions: close above prior 50-day closing high on >= 1.5x volume
bo_day = (C > C.shift().rolling(50).max()) & (V >= 1.5 * V.shift().rolling(50).mean())
bo21 = bo_day[::-1].rolling(21, min_periods=21).max()[::-1].shift(-1) > 0
ok_fwd = fwd[63].notna()


def entries(mask, gap=10):
    """First day of a signal: true today, false on each of the previous `gap` sessions."""
    if gap == 0:
        return mask
    prev = mask.shift().rolling(gap, min_periods=1).max().fillna(0).astype(bool)
    return mask & ~prev


def vals(frame, e):
    return frame.where(e).stack().dropna()


def stats(mask, name, gap=10):
    e = entries(mask.fillna(False), gap) & ok_fwd
    s = {"rule": name, "signals": int(e.values.sum())}
    if s["signals"] == 0:
        return s
    for k in (21, 63):
        x = vals(fwdu[k], e)
        s[f"vsAvg_avg_{k}d"] = x.mean()
        s[f"vsAvg_med_{k}d"] = x.median()
        s[f"vsAvg_hit_{k}d"] = (x > 0).mean() * 100
    x = vals(fwd[63], e)
    s["vsNifty_avg_63d"] = x.mean()
    s["vsNifty_hit_63d"] = (x > 0).mean() * 100
    s["fell10_3m"] = vals(dd10.astype(float), e).mean() * 100
    s["broke_out_1m"] = vals(bo21.astype(float), e).mean() * 100
    u = vals(fwdu[63], e)
    mon = u.groupby(u.index.get_level_values(0).to_period("M")).mean()
    s["t_stat_monthly"] = mon.mean() / (mon.std() / np.sqrt(len(mon))) if len(mon) > 2 else np.nan
    by = u.groupby(u.index.get_level_values(0).year).mean()
    s["years_beating_avg"] = f"{int((by > 0).sum())}/{len(by)}"
    s["by_year_vsAvg_63d"] = " ".join(f"{y}:{v:+.1f}" for y, v in by.items())
    return s


rows = []
allday = liq & ok_fwd
rows.append(stats(allday, "All liquid stock-days (baseline)", gap=0))
rows.append(stats(base, "Squeeze + above 200-day (no near-high rule)"))
d50 = C / hi50 - 1
rows.append(stats(base & (d50 >= -0.05), "  … within 5% of 50-day high (CURRENT RULE)"))
rows.append(stats(base & (d50 < -0.05) & (d50 >= -0.15), "  … 5–15% below 50-day high"))
rows.append(stats(base & (d50 < -0.15), "  … more than 15% below 50-day high"))
rows.append(stats(current & (prior_run > 0.30), "Current rule, after a >30% run in the prior 3 months"))
rows.append(stats(current & ((prior_run >= 0.10) & (prior_run <= 0.30)), "Current rule, after a 10–30% run"))
rows.append(stats(current & (prior_run < 0.10), "Current rule, after <10% (no real run)"))
part1 = pd.DataFrame(rows)

combo = []
keys = list(F)
for r in range(0, len(keys) + 1):
    for ks in combinations(keys, r):
        msk = current.copy()
        for k in ks:
            msk = msk & F[k]
        combo.append(stats(msk, "+".join(ks) if ks else "(current rule)") | {"n_filters": r})
part2 = pd.DataFrame(combo)

with pd.ExcelWriter(OUT / "breakout_backtest.xlsx") as xw:
    part1.to_excel(xw, sheet_name="Near_high_question", index=False)
    part2.to_excel(xw, sheet_name="Filter_combinations", index=False)
part1.to_csv(OUT / "part1.csv", index=False)
part2.to_csv(OUT / "part2.csv", index=False)
print(f"done {time.time()-t0:.0f}s")

# ---------------- extra: prior-run as a filter
P20, P30 = prior_run > 0.20, prior_run > 0.30
extra = [stats(current & P20, "P20 (run >20% before base)"), stats(current & P30, "P30 (run >30% before base)"),
         stats(current & P20 & F["H"], "P20+H"), stats(current & P30 & F["H"], "P30+H"),
         stats(current & F["R"] & F["H"], "R+H"), stats(current & P20 & F["R"] & F["H"], "P20+R+H"),
         stats(liq & squeeze & up200 & (d50 >= -0.15) & F["H"] & F["R"], "R+H with near-high loosened to 15%")]
# signals per month for current rule vs R+H
ex = pd.DataFrame(extra)
ex.to_csv(OUT / "part3.csv", index=False)
for nm, msk in [("current", current), ("R+H", current & F["R"] & F["H"]), ("P20+R+H", current & P20 & F["R"] & F["H"])]:
    daily = (msk & liq).sum(axis=1)
    print(nm, "stocks on the list on a typical day: median", int(daily[daily.index >= "2022-11-01"].median()),
          "| range", int(daily[daily.index >= "2022-11-01"].quantile(.1)), "-", int(daily[daily.index >= "2022-11-01"].quantile(.9)))
