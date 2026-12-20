"""Exit-rule back-test on top of momentum_backtest.py (Dec-2026 research).

Exit rules (checked between rebalances; sale at the next trading day's open):
  trail  : close falls `p` (e.g. 0.20) below the highest close since purchase      - checked daily
  target : close >= (1 + p) x average cost                                          - checked daily
  ma     : month-end close below its p-day moving average (50/100/200)              - checked month-end
  ma_daily: any close below its p-day moving average                                - checked daily
  (for both MA rules a replacement must itself be above its p-day average at the previous close)
  screen : no longer passes the momentum screen at month-end                        - checked month-end
  rank   : month-end rank on the screen worse than p (or not on it)                 - checked month-end
  score  : month-end score below p (or not on the screen)                           - checked month-end
  mkt    : whole portfolio to cash while the index (p = 'Nifty 50' / 'Nifty Smallcap 250') is below its
           200-day average at month-end; buys back (full rebalance) the first month-end it is above.
replace=False: sale money waits in cash (6.5%/yr) until the next rebalance; True: the next-ranked stock from the
latest month-end list is bought straight away (not one sold since the last rebalance).
min_score: only stocks with score >= min_score are bought; unfilled slots stay in cash.
Weights are always 1/n of the portfolio per slot, so empty slots are cash, not spread over fewer stocks.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from momentum_backtest import (BUY_COST, CASH_RATE, DP_CHARGE, SELL_COST, SIP, _px, _sell, fy, fy_tax, screen)


@dataclass
class XCfg:
    name: str
    n: int = 12
    every: int = 3
    exit: str = ""
    p: object = None
    replace: bool = False
    min_score: float = 0.0
    start: str = "2022-11-01"
    lag: int = 1
    sip: float = SIP


def screens_cache(f, pu_month, dates):
    me = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max()
    return {t: screen(f, pu_month, t) for t in me[me >= "2022-10-01"]}


def simulate_x(cfg, f, W, cache, dates, IC):
    O, C, H, L = W["open"], f["C"], W["high"], W["low"]
    me = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max()
    me = me[(me >= cfg.start) & (me < dates[-1])]
    reb = {}
    for k, t in enumerate(me):
        pos = dates.get_loc(t)
        if pos + cfg.lag < len(dates):
            reb[dates[pos + cfg.lag]] = (t, k % cfg.every == 0)
    sma = C.rolling(int(cfg.p)).mean() if cfg.exit in ("ma", "ma_daily") else None
    if cfg.exit == "mkt":
        idx = IC[cfg.p]
        idx200 = idx.rolling(200).mean()

    def locked(i, d):
        return O.at[d, i] == H.at[d, i] == L.at[d, i] and O.at[d, i] > 1.019 * C[i].loc[:d].iloc[-2]

    def buyable(lst, d, exclude):
        return [i for i in lst.index if i not in exclude and not np.isnan(O.at[d, i]) and not locked(i, d)
                and lst.at[i, "score"] >= cfg.min_score]

    lots, peak = {}, {}
    cash, units = 0.0, 0.0
    flows_pre, flows_tax, gains_fy, cf, cur_fy = [], [], [], {"st": 0.0, "lt": 0.0}, None
    traded, values, navs, exits, picks = 0.0, {}, [], [], []
    pending = {}                      # isin -> reason, to sell at next open
    sold_since_reb = set()
    last_list = None
    mkt_off = False
    first = min(reb)

    def pv_at(d):
        return cash + sum(sum(l[0] for l in Ls) * _px(O, C, i, d) for i, Ls in lots.items())

    def buy(i, amount, d):
        nonlocal cash, traded
        p = _px(O, C, i, d)
        amount = min(amount, cash)
        if amount <= 0:
            return
        q = amount / (p * (1 + BUY_COST))
        if i not in lots:
            peak[i] = p
        lots.setdefault(i, []).append([q, p * (1 + BUY_COST), d])
        cash -= amount
        traded += amount

    def sell(i, d, qty=None, reason=None):
        nonlocal cash, traded, gains_fy
        p = _px(O, C, i, d)
        c2, g, tv = _sell(lots, i, qty, p, d)
        cash += c2
        gains_fy += g
        traded += tv
        if i not in lots:
            peak.pop(i, None)
        if reason:
            exits.append({"date": d, "isin": i, "reason": reason, "price": p})
            sold_since_reb.add(i)

    for d in dates[dates >= first]:
        if cur_fy is not None and fy(d) != cur_fy:
            tax, cf = fy_tax(gains_fy, cf)
            if tax > 0:
                flows_tax.append((d, -tax))
            gains_fy = []
        cur_fy = fy(d)
        cash *= 1 + CASH_RATE
        # ---- 1. month-end checks happen on the signal date t; executed on this trade day d
        if d in reb:
            t, full = reb[d]
            last_list = cache[t]
            if cfg.exit == "mkt":
                off_now = idx.loc[t] < idx200.loc[t]
                if off_now and not mkt_off:
                    for i in list(lots):
                        pending[i] = "market below 200-day"
                if not off_now and mkt_off:
                    full = True                       # buy back straight away
                mkt_off = off_now
            elif not full and lots:
                for i in list(lots):
                    if cfg.exit == "ma" and not np.isnan(sma.at[t, i]) and C.at[t, i] < sma.at[t, i]:
                        pending[i] = f"below {cfg.p}-day avg"
                    elif cfg.exit == "screen" and i not in last_list.index:
                        pending[i] = "off screen"
                    elif cfg.exit == "rank":
                        r = last_list.index.get_loc(i) + 1 if i in last_list.index else 10 ** 6
                        if r > cfg.p:
                            pending[i] = f"rank > {cfg.p}"
                    elif cfg.exit == "score" and (i not in last_list.index or last_list.at[i, "score"] < cfg.p):
                        pending[i] = f"score < {cfg.p}"
        # ---- 2. execute pending exits at today's open
        if pending:
            for i, why in list(pending.items()):
                if i in lots:
                    sell(i, d, None, why)
            if cfg.replace and last_list is not None and not mkt_off and not (d in reb and reb[d][1]):
                pv = pv_at(d)
                cand = buyable(last_list, d, set(lots) | sold_since_reb)
                if sma is not None:
                    prev = dates[dates.get_loc(d) - 1]
                    cand = [i for i in cand if not np.isnan(sma.at[prev, i]) and C.at[prev, i] >= sma.at[prev, i]]
                for i in cand[:max(0, cfg.n - len(lots))]:
                    buy(i, pv / cfg.n, d)
            pending = {}
        # ---- 3. rebalance / SIP day
        if d in reb:
            t, full_sched = reb[d]
            full = full_sched or (cfg.exit == "mkt" and full)
            pv = pv_at(d)
            nav = pv / units if units else 1.0
            units += cfg.sip / nav
            cash += cfg.sip
            flows_pre.append((d, -cfg.sip))
            if mkt_off:
                target = []
            elif full:
                sold_since_reb = set()
                target = buyable(last_list, d, set())[:cfg.n]
                picks.append({"rebalance": d, "holdings": ",".join(target), "n_slots_filled": len(target)})
            else:
                target = list(lots)
            for i in list(lots):
                if i not in target:
                    sell(i, d)
            pv = pv_at(d)
            w = pv / cfg.n
            if full:
                for i in target:
                    if i in lots:
                        p = _px(O, C, i, d)
                        have = sum(l[0] for l in lots[i]) * p
                        if have - w > 0.02 * w:
                            sell(i, d, (have - w) / p)
            for i in target:
                p = _px(O, C, i, d)
                have = sum(l[0] for l in lots.get(i, [])) * p
                if w - have > (0.02 * w if full else 0):
                    buy(i, w - have, d)
        # ---- 4. close: value, peaks, daily exit triggers
        val = cash
        for i, Ls in lots.items():
            c = C.at[d, i]
            if np.isnan(c):
                c = C[i].loc[:d].dropna().iloc[-1]
            val += sum(l[0] for l in Ls) * c
            peak[i] = max(peak.get(i, c), c)
            if cfg.exit == "trail" and c <= (1 - cfg.p) * peak[i]:
                pending[i] = f"trailing stop {int(cfg.p * 100)}%"
            elif cfg.exit == "ma_daily" and not np.isnan(sma.at[d, i]) and c < sma.at[d, i]:
                pending[i] = f"closed below {cfg.p}-day avg"
            elif cfg.exit == "target":
                q = sum(l[0] for l in Ls)
                avg = sum(l[0] * l[1] for l in Ls) / q
                if c >= (1 + cfg.p) * avg:
                    pending[i] = f"profit target +{int(cfg.p * 100)}%"
        values[d] = val
        navs.append((d, val / units if units else np.nan))
    end = dates[-1]
    final = values[end]
    liq = list(gains_fy)
    for i, Ls in lots.items():
        p = C.at[end, i]
        for q, cps, d0 in Ls:
            liq.append((end, q * p * (1 - SELL_COST) - q * cps, (end - d0).days > 365))
    tax_end, _ = fy_tax(liq, cf)
    return {"final": final, "final_after_tax": final - tax_end - DP_CHARGE * len(lots),
            "nav": pd.Series(dict(navs)), "flows_pre": flows_pre, "flows_tax": flows_tax, "traded": traded,
            "values": pd.Series(values), "exits": pd.DataFrame(exits), "picks": pd.DataFrame(picks)}
