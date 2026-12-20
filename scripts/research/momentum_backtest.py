"""Momentum screener back-test (Dec-2026 research).

Universe each month = top 750 NSE stocks by 6-month median traded value AT THAT TIME (pit_universe.csv),
plus the screener's own rules: median traded value >= Rs 3 cr, >= 253 sessions of history.
Signal: last trading day's close of each month. Trades: next trading day's OPEN (1st trading day).
Screen = app's Momentum screen (close > 200 DMA, 50 DMA > 200 DMA, within 25% of 52-week high,
6M return > Nifty 50's); score = app's score A (z of 6M/vol and 12M/vol, averaged, ranked).
Costs: STT, stamp, exchange, SEBI, GST, DP charge, 0.2% slippage each side. Zero brokerage.
Idle cash earns 6.5% a year (liquid fund). Fractional shares.
Tax: FIFO lots; STCG 15% / LTCG 10% (Rs 1 lakh exempt) before 23-Jul-2024, then 20% / 12.5% (Rs 1.25 lakh),
+4% cess; set-off and carry-forward of losses; paid by the investor at each 31-Mar (extra cash flow).
"""
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from app_lib.prices import _links  # noqa: E402

RES = Path("data/research")
SIP = 100_000
CASH_RATE = 1.065 ** (1 / 252) - 1
BUY_COST = 0.001 + 0.00015 + 0.0000297 + 0.000001 + 0.18 * (0.0000297 + 0.000001) + 0.002
SELL_COST = 0.001 + 0.0000297 + 0.000001 + 0.18 * (0.0000297 + 0.000001) + 0.002
DP_CHARGE = 18.1                      # Rs per stock sold per day, incl. GST
TAX_SWITCH = pd.Timestamp("2024-07-23")


# ================================================================== data
def load():
    pu = pd.read_csv(RES / "pit_universe.csv", parse_dates=["month_end"])
    # ordinary shares only: INE... ISINs. Drops ETFs (INF..., incl. liquid/gold/silver ETFs) and
    # partly-paid / DVR lines (IN9...), which NSE lists alongside shares.
    pu = pu[pu["isin"].str.startswith("INE")]
    isins = set(pu["isin"])
    link = _links()
    want = isins | {o for o, n in link.items() if n in isins}
    files = sorted(Path("data/prices/raw").glob("*/*.parquet"))
    cols = ["date", "isin", "symbol", "series", "open", "high", "low", "close", "volume", "value"]
    px = pd.concat([pd.read_parquet(f, columns=cols, filters=[("isin", "in", sorted(want))]) for f in files])
    px = px[px["series"].isin(["EQ", "BE", "BZ"])]
    px["isin"] = px["isin"].map(lambda i: link.get(i, i))
    px = px.sort_values(["isin", "date", "series"]).drop_duplicates(["isin", "date"], keep="first")
    acts = []
    for f in ["data/prices/corporate_actions.csv", RES / "extra_actions.csv"]:
        if Path(f).exists():
            a = pd.read_csv(f, parse_dates=["ex_date"])
            acts.append(a[a["status"].isin(["applied", "manual_apply"]) & a["factor"].notna()][["isin", "ex_date", "factor"]])
    ca = pd.concat(acts).drop_duplicates(["isin", "ex_date"])
    ca = ca[ca["isin"].isin(isins)]
    px["adj"] = 1.0
    for isin, g in ca.groupby("isin"):
        m = (px["isin"] == isin).values
        d = px.loc[m, "date"].values
        f = np.ones(m.sum())
        for ex, fac in zip(g["ex_date"].values, g["factor"].values):
            f *= np.where(d < ex, float(fac), 1.0)
        px.loc[m, "adj"] = f
    for c in ("open", "high", "low", "close"):
        px[c] = px[c] / px["adj"]
    px["volume"] = px["volume"] * px["adj"]
    W = {c: px.pivot(index="date", columns="isin", values=c).sort_index() for c in
         ["open", "high", "low", "close", "value"]}
    sym = px.sort_values("date").groupby("isin")["symbol"].last()
    idx = pd.concat([pd.read_parquet(f, columns=["date", "index", "open", "close"])
                     for f in sorted(Path("data/indices").glob("*.parquet"))])
    idx["index"] = idx["index"].str.strip()
    idx = idx.drop_duplicates(["date", "index"], keep="last")
    IC = idx.pivot(index="date", columns="index", values="close").sort_index()
    IO = idx.pivot(index="date", columns="index", values="open").sort_index()
    dates = IC.index[IC["Nifty 50"].notna()]
    W = {k: v.reindex(dates) for k, v in W.items()}
    return pu, W, sym, IC.reindex(dates), IO.reindex(dates), dates


# ================================================================== features
def features(W, IC):
    C = W["close"].ffill(limit=5)
    H = W["high"]
    f = {"C": C}
    f["hist"] = W["close"].notna().cumsum()
    f["liq"] = W["value"].rolling(20, min_periods=10).median() / 1e7
    f["sma50"], f["sma200"] = C.rolling(50).mean(), C.rolling(200).mean()
    f["hi52"] = H.rolling(252, min_periods=200).max()
    f["vol"] = C.pct_change(fill_method=None).rolling(252, min_periods=120).std() * np.sqrt(250)
    f["r6"], f["r12"] = C / C.shift(126) - 1, C / C.shift(252) - 1
    f["r6s"], f["r12s"] = C.shift(21) / C.shift(147) - 1, C.shift(21) / C.shift(273) - 1
    n = IC["Nifty 50"]
    f["n6"] = n / n.shift(126) - 1
    f["n200"] = n.rolling(200).mean()
    return f


def screen(f, pu_month, t, skip=False):
    """Ranked list of stocks passing the momentum screen at month-end t."""
    univ = pu_month.get(t, set())
    row = {k: (v.loc[t] if isinstance(v, pd.DataFrame) else None) for k, v in f.items()}
    cols = [c for c in univ if c in row["C"].index]
    need = 274 if skip else 253
    d = pd.DataFrame({k: row[k][cols] for k in ["C", "hist", "liq", "sma50", "sma200", "hi52", "vol", "r6", "r12",
                                                 "r6s", "r12s"]})
    d = d[(d["hist"] >= need) & (d["liq"] >= 3) & d["vol"].gt(0)]
    r6, r12 = (d["r6s"], d["r12s"]) if skip else (d["r6"], d["r12"])
    a, b = r6 / d["vol"], r12 / d["vol"]
    ok = a.notna() & b.notna()
    z = ((a - a[ok].mean()) / a[ok].std() + (b - b[ok].mean()) / b[ok].std()) / 2
    d["score"] = z.rank(pct=True) * 100
    p = d[(d["C"] > d["sma200"]) & (d["sma50"] > d["sma200"]) & (d["C"] >= 0.75 * d["hi52"])
          & (d["r6"] > f["n6"].loc[t]) & d["score"].notna()]
    return p.sort_values("score", ascending=False)


# ================================================================== tax
def tax_rates(d):
    return (0.15, 0.10, 100_000) if d < TAX_SWITCH else (0.20, 0.125, 125_000)


def fy(d):
    return d.year if d.month >= 4 else d.year - 1


def fy_tax(gains, cf):
    """gains: list of (date, amount, is_long). cf: dict carried-forward losses {'st':x,'lt':y} (positive numbers).
    Returns tax, new cf."""
    if not gains:
        return 0.0, cf
    st = {}
    lt = {}
    for d, g, lng in gains:
        rs, rl, ex = tax_rates(d)
        (lt if lng else st)[rl if lng else rs] = (lt if lng else st).get(rl if lng else rs, 0) + g
        exempt = ex
    st_pos = {r: v for r, v in st.items() if v > 0}
    lt_pos = {r: v for r, v in lt.items() if v > 0}
    st_loss = -sum(v for v in st.values() if v < 0) + cf["st"]
    lt_loss = -sum(v for v in lt.values() if v < 0) + cf["lt"]

    def absorb(pos, loss):
        for r in sorted(pos, reverse=True):          # offset the highest-taxed gains first
            u = min(pos[r], loss)
            pos[r] -= u
            loss -= u
        return loss
    st_loss = absorb(st_pos, st_loss)                 # ST losses: against ST, then LT
    lt_loss = absorb(lt_pos, lt_loss)                 # LT losses: only against LT
    st_loss = absorb(lt_pos, st_loss)
    ex_left = exempt
    for r in sorted(lt_pos):                          # exemption against the lowest-rate LT first (conservative)
        u = min(lt_pos[r], ex_left)
        lt_pos[r] -= u
        ex_left -= u
    tax = (sum(r * v for r, v in st_pos.items()) + sum(r * v for r, v in lt_pos.items())) * 1.04
    return tax, {"st": st_loss, "lt": lt_loss}


# ================================================================== simulation
@dataclass
class Cfg:
    name: str
    n: int = 12
    every: int = 1                 # rebalance every k months
    buffer: int = 0                # keep a holding while its rank <= buffer (0 = off)
    skip: bool = False
    regime: bool = False           # hold cash when Nifty 50 < its 200-day average at the signal date
    start: str = "2022-10-01"
    sip: float = SIP
    lag: int = 1                   # trade on the lag-th trading day after the signal
    log: list = field(default_factory=list)


def simulate(cfg, f, W, pu_month, dates, IC, keep_trades=False):
    O, C = W["open"], f["C"]
    month_ends = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max()
    month_ends = month_ends[(month_ends >= cfg.start) & (month_ends < dates[-1])]
    reb = {}
    for k, t in enumerate(month_ends):
        pos = dates.get_loc(t)
        if pos + cfg.lag < len(dates):
            reb[dates[pos + cfg.lag]] = (t, k % cfg.every == 0)
    lots = {}          # isin -> list of [qty, cost_per_share, date]
    cash = 0.0
    nav_units, units = [], 0.0
    flows_pre, flows_tax = [], []
    gains_fy, cf, cur_fy = [], {"st": 0.0, "lt": 0.0}, None
    traded, picks_log, trades = 0.0, [], []
    values = {}
    first = min(reb)
    for d in dates[dates >= first]:
        # FY end tax (before trading on the first day of a new FY)
        if cur_fy is not None and fy(d) != cur_fy:
            tax, cf = fy_tax(gains_fy, cf)
            if tax > 0:
                flows_tax.append((d, -tax))
            gains_fy = []
        cur_fy = fy(d)
        cash *= 1 + CASH_RATE
        if d in reb:
            t, full = reb[d]
            pv = cash + sum(sum(l[0] for l in L) * _px(O, C, i, d) for i, L in lots.items())
            nav = pv / units if units else 1.0
            if cfg.sip:
                units += cfg.sip / nav
                cash += cfg.sip
                flows_pre.append((d, -cfg.sip))
            elif not units:
                units, cash = 1_200_000, 1_200_000.0
                flows_pre.append((d, -1_200_000.0))
            held = set(lots)
            if full:
                lst = screen(f, pu_month, t, cfg.skip)
                off = cfg.regime and IC["Nifty 50"].loc[t] < f["n200"].loc[t]
                # can't buy a stock locked at its upper circuit all day (open = high = low, gapped up)
                avail = [i for i in lst.index if not np.isnan(O.at[d, i])
                         and not (O.at[d, i] == W["high"].at[d, i] == W["low"].at[d, i]
                                  and O.at[d, i] > 1.019 * C[i].loc[:d].iloc[-2])]
                if off:
                    target = []
                elif cfg.buffer:
                    rank = {i: k + 1 for k, i in enumerate(avail)}
                    keep = [i for i in held if rank.get(i, 999) <= cfg.buffer]
                    keep = sorted(keep, key=lambda i: rank[i])[:cfg.n]
                    target = keep + [i for i in avail if i not in keep][:cfg.n - len(keep)]
                else:
                    target = avail[:cfg.n]
                picks_log.append({"rebalance": d, "signal": t, "n_passing": len(lst), "cash_mode": off,
                                  "holdings": ",".join(target), "scores": ",".join(f"{lst.loc[i, 'score']:.0f}" for i in target)})
            else:
                target = [i for i in held if not np.isnan(O.at[d, i])] or list(held)
            # sell everything not in target
            for i in list(lots):
                if i not in target:
                    c2, g, tv = _sell(lots, i, None, _px(O, C, i, d), d)
                    cash += c2
                    gains_fy += g
                    traded += tv
                    if keep_trades:
                        trades.append((d, i, "sell", tv))
            pv = cash + sum(sum(l[0] for l in L) * _px(O, C, i, d) for i, L in lots.items())
            if target:
                w = pv / len(target)
                for i in target:
                    p = _px(O, C, i, d)
                    have = sum(l[0] for l in lots.get(i, [])) * p
                    diff = w - have
                    if full and diff < -0.02 * w:            # trim overweight holdings (full rebalance only)
                        q = -diff / p
                        c2, g, tv = _sell(lots, i, q, p, d)
                        cash += c2
                        gains_fy += g
                        traded += tv
                pv_cash = cash
                for i in target:
                    p = _px(O, C, i, d)
                    have = sum(l[0] for l in lots.get(i, [])) * p
                    diff = min(w - have, pv_cash)
                    if diff > 0.02 * w or (not full and diff > 0):
                        q = diff / (p * (1 + BUY_COST))
                        lots.setdefault(i, []).append([q, p * (1 + BUY_COST), d])
                        pv_cash -= diff
                        traded += diff
                        if keep_trades:
                            trades.append((d, i, "buy", diff))
                cash = pv_cash
        val = cash + sum(sum(l[0] for l in L) * C.at[d, i] for i, L in lots.items() if not np.isnan(C.at[d, i]))
        values[d] = val
        nav_units.append((d, val / units if units else np.nan))
    # end: value and after-tax liquidation
    end = dates[-1]
    final = values[end]
    liq_gains = list(gains_fy)
    for i, L in lots.items():
        p = C.at[end, i]
        for q, cps, d0 in L:
            g = q * p * (1 - SELL_COST) - q * cps
            liq_gains.append((end, g, (end - d0).days > 365))
    tax_end, _ = fy_tax(liq_gains, cf)
    nav = pd.Series(dict(nav_units))
    return {"final": final, "final_after_tax": final - tax_end - DP_CHARGE * len(lots), "nav": nav,
            "flows_pre": flows_pre, "flows_tax": flows_tax, "traded": traded,
            "values": pd.Series(values), "picks": pd.DataFrame(picks_log), "trades": trades}


def _px(O, C, i, d):
    p = O.at[d, i]
    return p if not np.isnan(p) else C.at[d, i] if not np.isnan(C.at[d, i]) else C[i].loc[:d].dropna().iloc[-1]


def _sell(lots, i, qty, p, d):
    """Sell qty (None = all) FIFO. Returns cash received, list of gains, traded value."""
    L = lots[i]
    total = sum(l[0] for l in L)
    q_left = total if qty is None else min(qty, total)
    gains, cash = [], 0.0
    tv = q_left * p
    while q_left > 1e-12 and L:
        q, cps, d0 = L[0]
        u = min(q, q_left)
        proceeds = u * p * (1 - SELL_COST)
        gains.append((d, proceeds - u * cps, (d - d0).days > 365))
        cash += proceeds
        L[0][0] -= u
        q_left -= u
        if L[0][0] <= 1e-12:
            L.pop(0)
    cash -= DP_CHARGE
    if not L:
        del lots[i]
    return cash, gains, tv


# ================================================================== index SIP benchmark
def index_sip(name, IC, IO, rebal_dates, start=None, sip=SIP):
    s_c, s_o = IC[name], IO[name]
    lots, flows = [], []
    for d in rebal_dates:
        if start and d < pd.Timestamp(start):
            continue
        p = s_o.get(d)
        if p is None or np.isnan(p) or p <= 0:
            p = s_c.get(d)                      # no opening level published -> that day's close
        if p is None or np.isnan(p) or p <= 0:
            continue
        lots.append([sip / p, p, d])
        flows.append((d, -sip))
    end = IC.index[-1]
    pe = s_c.loc[:end].dropna().iloc[-1]
    final = sum(q for q, _, _ in lots) * pe
    gains = [(end, q * pe - q * c, (end - d0).days > 365) for q, c, d0 in lots]
    tax, _ = fy_tax(gains, {"st": 0, "lt": 0})
    return {"final": final, "final_after_tax": final - tax, "flows_pre": flows, "flows_tax": []}


# ================================================================== metrics
def xirr(flows):
    ds = np.array([(d - flows[0][0]).days / 365.25 for d, _ in flows])
    v = np.array([a for _, a in flows])
    lo, hi = -0.99, 5.0
    for _ in range(200):
        mid = (lo + hi) / 2
        npv = (v / (1 + mid) ** ds).sum()
        lo, hi = (mid, hi) if npv > 0 else (lo, mid)
    return mid * 100


def summary(res, end, nifty_nav=None):
    pre = res["flows_pre"] + [(end, res["final"])]
    post = sorted(res["flows_pre"] + res["flows_tax"], key=lambda x: x[0]) + [(end, res["final_after_tax"])]
    invested = -sum(a for _, a in res["flows_pre"])
    taxes = -sum(a for _, a in res["flows_tax"]) + (res["final"] - res["final_after_tax"])
    out = {"invested_L": invested / 1e5, "final_value_L": res["final"] / 1e5,
           "xirr_pre_tax": xirr(pre), "xirr_after_tax": xirr(post), "tax_paid_L": taxes / 1e5}
    nav = res.get("nav")
    if nav is not None:
        nav = nav.dropna()
        yrs = (nav.index[-1] - nav.index[0]).days / 365.25
        out["cagr_strategy"] = ((nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1) * 100
        out["max_drawdown"] = ((nav / nav.cummax()) - 1).min() * 100
        dr = nav.pct_change().dropna()
        out["volatility"] = dr.std() * np.sqrt(250) * 100
        r12 = nav / nav.shift(250) - 1
        out["worst_12m"] = r12.min() * 100
        out["best_12m"] = r12.max() * 100
        out["pct_12m_negative"] = (r12.dropna() < 0).mean() * 100
        mo = nav.resample("ME").last().pct_change().dropna()
        out["worst_month"] = mo.min() * 100
        if nifty_nav is not None:
            nm = nifty_nav.resample("ME").last().pct_change().reindex(mo.index)
            out["pct_months_beating_nifty"] = (mo > nm).mean() * 100
        out["turnover_x_per_year"] = res["traded"] / res["values"].mean() / yrs
        yr = nav.resample("YE").last()
        first = nav.iloc[0]
        prev = first
        for y, v in yr.items():
            out[f"ret_{y.year}"] = (v / prev - 1) * 100
            prev = v
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    pu, W, sym, IC, IO, dates = load()
    print("loaded", W["close"].shape, f"{time.time()-t0:.0f}s")
