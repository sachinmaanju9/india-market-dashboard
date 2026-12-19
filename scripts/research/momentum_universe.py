"""Point-in-time universe for the momentum back-test (Dec-2026 research).

1. Every month-end from Oct-2022: rank all NSE main-board stocks (series EQ/BE/BZ) by median daily traded
   value over the previous 126 sessions; keep the top 750 -> data/research/pit_universe.csv
   (only uses information available on that date, so no survivorship bias).
2. For stocks in any month's top 750 that are NOT in today's 835-stock universe, detect splits / bonuses /
   demergers with the same v3 method as step4_backfill (yfinance step + NSE open gap)
   -> data/research/extra_actions.csv. Stocks Yahoo no longer carries (delisted / renamed) get only the
   NSE open-gap rule.
Run on GitHub (needs Yahoo): run-task -> momentum-universe.   Local dry run: --no-yf
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import os  # noqa: E402
os.chdir(ROOT)
from step4_backfill import load_prices, yf_closes, _snap  # noqa: E402
from app_lib.prices import _links  # noqa: E402

OUT = Path("data/research")
TOP_N = 750


def universe(px):
    v = px.pivot_table(index="date", columns="isin", values="value", aggfunc="sum").sort_index()
    med = v.rolling(126, min_periods=100).median()
    month_ends = v.index.to_series().groupby(v.index.to_period("M")).max()
    rows = []
    for me in month_ends[month_ends >= "2022-10-01"]:
        r = med.loc[me].dropna().sort_values(ascending=False).head(TOP_N)
        rows += [{"month_end": me.date(), "isin": i, "rank": k + 1, "med_value_cr": round(val / 1e7, 2)}
                 for k, (i, val) in enumerate(r.items())]
    return pd.DataFrame(rows)


def detect(px, isins, sym_of, use_yf):
    yfc, missing = (yf_closes([sym_of[i] for i in isins], start="2021-10-20") if use_yf else ({}, []))
    print(f"yfinance prices for {len(yfc)}/{len(isins)}; missing {len(missing)}")
    ev = []
    for isin in isins:
        sym = sym_of[isin]
        g = px[px["isin"] == isin].set_index("date").sort_index()
        if len(g) < 3:
            continue
        close, opn = g["close"], g["open"]
        gap_open = opn / close.shift(1)
        handled = set()
        if sym in yfc:
            j = pd.concat([close.rename("raw"), yfc[sym].rename("yf")], axis=1, join="inner").dropna()
            j = j[j["yf"] > 0]
            ratio = j["raw"] / j["yf"]
            step = ratio.shift(1) / ratio
            for d in step[(step - 1).abs() > 0.08].index:
                pos = ratio.index.get_loc(d)
                f = ratio.iloc[max(0, pos - 5):pos].median() / ratio.iloc[pos:pos + 5].median()
                if abs(f - 1) < 0.08 or d not in close.index:
                    continue
                f = _snap(f)
                prev_d = close.index[close.index.get_loc(d) - 1]
                go = gap_open.get(d)
                if go is not None and not pd.isna(go) and abs(go * f - 1) >= abs(go - 1):
                    continue                                   # H1 yfinance glitch
                adj_open = opn[d] * f / close[prev_d] - 1
                ev.append({"isin": isin, "symbol": sym, "ex_date": d.date(), "factor": f,
                           "source": "yfinance step", "status": "applied" if -0.2 < adj_open < 0.2 else "review"})
                handled.add(d)
        for d, go in gap_open[gap_open <= 0.75].items():     # H3
            if d in handled or pd.isna(go):
                continue
            prev_d = close.index[close.index.get_loc(d) - 1]
            ev.append({"isin": isin, "symbol": sym, "ex_date": d.date(),
                       "factor": _snap(close[prev_d] / opn[d], tol=0.02, max_den=2),
                       "source": "NSE open gap", "status": "applied"})
    out = pd.DataFrame(ev)
    out["yf_available"] = out["symbol"].isin(yfc.keys()) if len(out) else []
    return out, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-yf", action="store_true")
    a = ap.parse_args()
    px = load_prices(["date", "isin", "symbol", "series", "open", "close", "value"])
    px = px[px["series"].isin(["EQ", "BE", "BZ"])]
    link = _links()
    px["isin"] = px["isin"].map(lambda i: link.get(i, i))
    px = px.sort_values(["isin", "date", "series"]).drop_duplicates(["isin", "date"], keep="first")
    u = universe(px)
    OUT.mkdir(parents=True, exist_ok=True)
    u.to_csv(OUT / "pit_universe.csv", index=False)
    m = pd.read_csv("data/universe/master.csv")
    have = set(m.loc[m["status"] == "active", "isin"])
    extra = sorted(set(u["isin"]) - have)
    sym_of = px.sort_values("date").groupby("isin")["symbol"].last().to_dict()
    print(f"months {u['month_end'].nunique()} | stocks ever in top {TOP_N}: {u['isin'].nunique()} | "
          f"already in our universe: {len(set(u['isin']) & have)} | extra: {len(extra)}")
    ev, missing = detect(px[px["isin"].isin(extra)], extra, sym_of, not a.no_yf)
    ev.to_csv(OUT / "extra_actions.csv", index=False)
    pd.DataFrame({"isin": [i for i in extra if sym_of[i] in missing],
                  "symbol": [sym_of[i] for i in extra if sym_of[i] in missing]}).to_csv(OUT / "extra_no_yf.csv", index=False)
    print(ev["source"].value_counts().to_string() if len(ev) else "no events")


if __name__ == "__main__":
    main()
