import pickle, pandas as pd
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Font, PatternFill, Alignment
R = pickle.load(open("/home/claude/research/results.pkl", "rb"))
ren = {"strategy": "Strategy", "invested_L": "Invested (₹ lakh)", "final_value_L": "Value 18-Dec-26 (₹ lakh)",
       "xirr_pre_tax": "SIP XIRR before tax %", "xirr_after_tax": "SIP XIRR after tax %", "tax_paid_L": "Tax (₹ lakh)",
       "cagr_strategy": "Lump-sum CAGR %", "max_drawdown": "Worst fall from peak %", "volatility": "Volatility %",
       "worst_12m": "Worst 12 months %", "best_12m": "Best 12 months %", "pct_12m_negative": "% of 12-month periods negative",
       "worst_month": "Worst month %", "pct_months_beating_nifty": "% months beating Nifty 50",
       "turnover_x_per_year": "Turnover (x per year)", "ret_2022": "Dec 2022 %", "ret_2023": "2023 %", "ret_2024": "2024 %",
       "ret_2025": "2025 %", "ret_2026": "2026 to 18-Dec %"}
def tidy(df):
    df = df.rename(columns=ren)
    return df[[c for c in ren.values() if c in df]]
readme = pd.DataFrame({"Item": [
    "Question", "Period", "Universe", "Screen & score", "Portfolio", "Trading", "Costs", "Cash", "Tax", "Benchmarks",
    "Checks done", "Caveats"], "Detail": [
    "Monthly SIP of ₹1 lakh into the top stocks of our Momentum screener - what return, what risk, and when to enter?",
    "Signals from 30-Nov-2022 (first month with 1 year of history) to 30-Nov-2026; 49 SIP instalments Dec-2022 to Dec-2026; valued at 18-Dec-2026 close.",
    "Ordinary shares only (ETFs, incl. liquid/gold/silver ETFs, and partly-paid/DVR lines excluded - corrected 20-Dec; the 19-Dec version wrongly included ETFs). Point-in-time: each month, the top 750 NSE main-board stocks by 6-month median traded value AT THAT TIME (1,324 different stocks over the period, incl. ones since delisted or dropped). Plus the screener's rules: ≥ ₹3 cr median daily value, ≥ 1 year history. Splits/bonuses/demergers adjusted (Yahoo + NSE open-gap rule).",
    "Exactly the app's Momentum screen: close > 200-DMA, 50-DMA > 200-DMA, within 25% of 52-week high, 6M return > Nifty 50. Score = z-score of 6M and 12M return ÷ volatility, averaged, ranked.",
    "Equal weight. 'Full rebalance' resets every holding to equal weight each time; new SIP money goes in the same way.",
    "Ranked on the month's last close; bought/sold at the next trading day's OPEN. A stock locked at its upper circuit that morning is skipped (next-ranked bought).",
    "STT 0.1% each side, stamp 0.015% on buys, exchange/SEBI charges + GST, DP charge ₹18 per stock sold, 0.2% slippage each side. Zero brokerage. Fractional shares.",
    "Idle cash earns 6.5% a year (liquid fund).",
    "FIFO lots. STCG 15% / LTCG 10% (₹1 lakh exempt) before 23-Jul-2024, then 20% / 12.5% (₹1.25 lakh exempt); +4% cess; losses set off and carried forward. Tax paid each 31-Mar from your pocket (counted as extra investment in after-tax XIRR); 'after tax' value assumes you sell everything on 18-Dec-2026.",
    "Same SIP dates into NSE price indices (no dividends, no fund expense ratio) - an index fund would get ~1% a year more from dividends and lose its expense ratio.",
    "Exit rules (sheet 'Exit rules'): checked between quarterly rebalances (daily for trailing stop / profit target, month-end for the rest), sold at next open; money either waits in cash until the next rebalance or buys the next-ranked stock. After-exit columns = what the sold stock did over the next 3 months. Engine's monthly result matches a hand recalculation of the picks (correlation 0.95); one pick re-checked with the app's own price loader; no split/bonus adjustment inside any holding month; biggest winners are real (RVNL, Mazagon Dock, Cupid, MTAR, STL Tech).",
    "Only 4 years, unusually strong for small/mid-cap momentum; most of the lead over indices came after mid-2025 (by Jun-2025 the SIP was level with a Smallcap 250 SIP). A few stock-months drive a lot: dropping the 10 best of 576 cuts the average monthly return from 2.7% to 1.8%. Fractional shares and ₹8k-per-stock lots ignore minimum lot practicalities."]})
with pd.ExcelWriter("/home/claude/research/momentum_backtest_v2.xlsx", engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="Read me", index=False)
    tidy(R["A"]).to_excel(xw, sheet_name="Headline (Dec-22 start)", index=False)
    tidy(R["A2"]).to_excel(xw, sheet_name="vs Nifty500 Mom 50 (May-23)", index=False)
    tidy(R["D"]).to_excel(xw, sheet_name="Variants", index=False)
    lag = pd.read_csv("/home/claude/research/lag.csv").rename(columns={"strategy": "Strategy", "trade_day": "Trading day of month",
          "xirr_pre": "SIP XIRR before tax %", "xirr_post": "SIP XIRR after tax %", "max_dd": "Worst fall %", "ret_2025": "2025 %"})
    lag.to_excel(xw, sheet_name="Trade-day sensitivity", index=False)
    cur = pd.read_csv("/home/claude/research/sip_curve.csv", index_col=0)
    cur.index = pd.to_datetime(cur.index).strftime("%b %Y"); cur.index.name = "Month end"
    cur.round(2).to_excel(xw, sheet_name="SIP value (₹ lakh)")
    et = pd.read_csv("/home/claude/research/entry_tables.csv")
    et.to_excel(xw, sheet_name="Entry study", index=False)
    pd.read_csv("/home/claude/research/picks_top12_monthly.csv").to_excel(xw, sheet_name="Top-12 holdings log", index=False)
    ex = pd.read_csv("/home/claude/research/exits_all.csv")
    ren2 = dict(ren, exits="No. of exits", after_exit_3m_avg="Sold stock next 3M: avg %", after_exit_3m_median="Sold stock next 3M: median %",
                after_exit_3m_vsNifty="Sold stock next 3M vs Nifty (avg, pts)", pct_exits_kept_falling="% of sold stocks that kept falling")
    ex = ex.rename(columns=ren2)[[c for c in list(ren.values()) + ["No. of exits", "Sold stock next 3M: median %",
        "Sold stock next 3M vs Nifty (avg, pts)", "% of sold stocks that kept falling"] if c in ex.rename(columns=ren2)]]
    ex.to_excel(xw, sheet_name="Exit rules", index=False)
    xl = pd.read_csv("/home/claude/research/exits_lag.csv").rename(columns={"strategy": "Strategy", "trade_day": "Trading day of month",
          "xirr_pre": "SIP XIRR before tax %", "xirr_post": "SIP XIRR after tax %", "max_dd": "Worst fall %", "worst_12m": "Worst 12 months %",
          "pct_12m_neg": "% of 12-month periods negative", "ret_2025": "2025 %"})
    xl.to_excel(xw, sheet_name="Exit rules - trade-day check", index=False)
    avg = xl.groupby("Strategy").mean(numeric_only=True).drop(columns="Trading day of month").sort_values("SIP XIRR after tax %", ascending=False)
    avg.reset_index().to_excel(xw, sheet_name="Exit rules - averages", index=False)
    wb = xw.book
    for ws in wb.worksheets:
        for c in ws[1]:
            c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="E8EEF7")
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for col in ws.columns:
            col = list(col)
            ws.column_dimensions[col[0].column_letter].width = min(48, max(9, max(len(str(c.value or "")) for c in col[1:40]) + 2) if len(col) > 1 else 12)
        for row in ws.iter_rows(min_row=2):
            for c in row:
                if isinstance(c.value, float):
                    c.number_format = "0.0"
        ws.freeze_panes = "B2"
    ws = wb["Read me"]; ws.column_dimensions["B"].width = 120
    for row in ws.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    ws = wb["SIP value (₹ lakh)"]
    ch = LineChart(); ch.title = "Value of a ₹1 lakh monthly SIP (₹ lakh)"; ch.height, ch.width = 10, 24
    ch.y_axis.title = "₹ lakh"
    data = Reference(ws, min_col=2, max_col=ws.max_column, min_row=1, max_row=ws.max_row)
    ch.add_data(data, titles_from_data=True); ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=ws.max_row))
    ws.add_chart(ch, "J2")
print("ok")
