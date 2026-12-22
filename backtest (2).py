"""
EMA 5 / EMA 200 crossover backtest (daily, long + short) on Binance spot data (USDT pairs).

Rules
-----
* Signal  : EMA5 crosses above EMA200 -> LONG, crosses below -> SHORT (checked on the close).
* Entry   : next day's open.
* Stop    : 2 x ATR(14) from entry (ATR taken at the signal bar). Never moved.
* TP1     : 2 x ATR -> exit TP1_FRAC (50%) of the position, SL stays where it was.
* TP2     : 4 x ATR -> exit TP2_FRAC (25% of original) of the position.
* Runner  : the rest exits on SL or on the opposite crossover (next open),
            which also opens the reverse trade.
* If SL and a TP are both touched in the same daily bar, SL is assumed first (conservative).
* Gaps    : stop fills at the open if price gaps through it.
* Sizing  : fixed CAPITAL_PER_TRADE USDT per trade, fractional shares allowed.
* Costs   : COST_PER_SIDE of notional on every fill (exchange fee + slippage).
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ settings
DATA_START = "2017-01-01"      # Binance spot starts Aug 2017; each coin starts at its own listing
TRADE_START = "2017-01-01"     # trades start once the EMA200 is warmed up (200 days after listing)
DATA_END = None                # None = today
FAST_EMA, SLOW_EMA, ATR_PERIOD = 5, 200, 14
SL_ATR, TP1_ATR, TP2_ATR = 2.0, 2.0, 4.0
TP1_FRAC, TP2_FRAC = 0.50, 0.25     # of the ORIGINAL position; remaining 25% = runner
CAPITAL_PER_TRADE = 1_000      # USDT per trade
COST_PER_SIDE = 0.001          # 0.1 % per side (Binance spot fee + slippage)
ALLOW_SHORTS = True
OUT_DIR = "results"

# Binance symbols. Pairs that are not on Binance spot (or were delisted) show up as NO DATA.
# Note: ZCASH = ZEC on Binance; TRX-USD and BNB-USD are taken as TRXUSDT and BNBUSDT.
PAIRS = {
    "BTC": "BTCUSDT", "ETH": "ETHUSDT", "XRP": "XRPUSDT", "SOL": "SOLUSDT", "ZEC": "ZECUSDT",
    "HYPE": "HYPEUSDT", "TRX": "TRXUSDT", "BNB": "BNBUSDT", "WBTC": "WBTCUSDT", "PAXG": "PAXGUSDT",
    "ADA": "ADAUSDT", "SUI": "SUIUSDT", "AVAX": "AVAXUSDT", "NEAR": "NEARUSDT", "UNI": "UNIUSDT",
    "DOGE": "DOGEUSDT", "LTC": "LTCUSDT", "PEPE": "PEPEUSDT", "LINK": "LINKUSDT", "DOT": "DOTUSDT",
    "BCH": "BCHUSDT", "HBAR": "HBARUSDT", "XLM": "XLMUSDT", "AAVE": "AAVEUSDT", "ICP": "ICPUSDT",
    "SHIB": "SHIBUSDT", "INJ": "INJUSDT", "NEXO": "NEXOUSDT", "WLD": "WLDUSDT", "FET": "FETUSDT",
    "FIL": "FILUSDT", "STX": "STXUSDT",
}
# data-api.binance.vision is Binance's public market-data mirror (api.binance.com blocks US IPs,
# which includes GitHub's runners).
HOSTS = ["https://data-api.binance.vision", "https://api.binance.com", "https://api1.binance.com"]


# ------------------------------------------------------------------ data
def fetch(symbol):
    """Download all daily klines for a Binance spot symbol (UTC days), dropping the unfinished candle."""
    import time
    import requests
    start_ms = int(pd.Timestamp(DATA_START).timestamp() * 1000)
    now_ms = int(time.time() * 1000)
    rows = []
    for host in HOSTS:
        rows, cur, ok = [], start_ms, True
        try:
            while True:
                r = requests.get(f"{host}/api/v3/klines", timeout=30,
                                 params=dict(symbol=symbol, interval="1d", startTime=cur, limit=1000))
                if r.status_code != 200:
                    ok = False
                    print(f"   {host} {symbol}: HTTP {r.status_code} {r.text[:80]}")
                    break
                batch = r.json()
                if not batch:
                    break
                rows += batch
                cur = batch[-1][6] + 1
                if len(batch) < 1000:
                    break
                time.sleep(0.15)
        except Exception as e:  # noqa
            ok = False
            print(f"   {host} {symbol}: error {e}")
        if ok and rows:
            break
        rows = []
    if not rows:
        return None
    d = pd.DataFrame(rows).iloc[:, :7]
    d.columns = ["t", "Open", "High", "Low", "Close", "Volume", "close_t"]
    d = d[d.close_t < now_ms]                      # keep only finished daily candles
    d.index = pd.to_datetime(d.t, unit="ms")
    d = d[["Open", "High", "Low", "Close"]].astype(float)
    d = d[(d > 0).all(axis=1)]
    return d if len(d) else None


# ------------------------------------------------------------------ engine
def backtest(df, symbol):
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(df) < SLOW_EMA + 50:
        return []
    c, h, l = df["Close"], df["High"], df["Low"]
    ema_f = c.ewm(span=FAST_EMA, adjust=False).mean()
    ema_s = c.ewm(span=SLOW_EMA, adjust=False, min_periods=SLOW_EMA).mean()
    diff = ema_f - ema_s
    up = ((diff > 0) & (diff.shift(1) <= 0)).to_numpy()
    dn = ((diff < 0) & (diff.shift(1) >= 0)).to_numpy()
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False, min_periods=ATR_PERIOD).mean().to_numpy()
    O, H, L, C = (df[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    idx = df.index
    t0 = pd.Timestamp(TRADE_START)

    trades, pos = [], None

    def exit_leg(p, frac, price, reason):
        q = p["qty"] if frac is None else min(p["qty"], p["qty0"] * frac)
        p["pnl"] += p["d"] * (price - p["entry"]) * q - COST_PER_SIDE * (price + p["entry"]) * q
        p["qty"] -= q
        p["last_reason"] = reason

    def finalize(p, date, i):
        risk_rs = p["qty0"] * SL_ATR * p["atr"]
        trades.append(dict(
            symbol=symbol, side="LONG" if p["d"] == 1 else "SHORT",
            entry_date=p["entry_date"], exit_date=date, entry_price=p["entry"],
            stop_price=p["sl"], pnl=p["pnl"], r_multiple=p["pnl"] / risk_rs,
            ret_pct=100 * p["pnl"] / CAPITAL_PER_TRADE, tp1_hit=p["tp1_hit"],
            tp2_hit=p["tp2_hit"], bars=i - p["entry_i"], exit_reason=p["last_reason"]))

    for i in range(1, len(df)):
        sig = 1 if up[i - 1] else (-1 if dn[i - 1] else 0)
        if sig == -1 and not ALLOW_SHORTS:
            sig_open = 0
        else:
            sig_open = sig

        # 1) opposite crossover -> close runner at today's open
        if pos is not None and sig == -pos["d"]:
            exit_leg(pos, None, O[i], "Opposite crossover")
            finalize(pos, idx[i], i)
            pos = None

        # 2) new entry at today's open
        if pos is None and sig_open != 0 and idx[i] >= t0 and not np.isnan(atr[i - 1]):
            a, d, e = atr[i - 1], sig_open, O[i]
            pos = dict(d=d, entry=e, atr=a, sl=e - d * SL_ATR * a,
                       tp1=e + d * TP1_ATR * a, tp2=e + d * TP2_ATR * a,
                       qty0=CAPITAL_PER_TRADE / e, qty=CAPITAL_PER_TRADE / e,
                       entry_date=idx[i], entry_i=i, pnl=0.0,
                       tp1_hit=False, tp2_hit=False, last_reason="")

        # 3) manage the position during today's bar
        if pos is not None:
            d = pos["d"]
            if (d == 1 and L[i] <= pos["sl"]) or (d == -1 and H[i] >= pos["sl"]):
                px = min(O[i], pos["sl"]) if d == 1 else max(O[i], pos["sl"])
                exit_leg(pos, None, px, "Stop loss after TP1" if pos["tp1_hit"] else "Stop loss")
                finalize(pos, idx[i], i)
                pos = None
                continue
            hit = lambda lvl: (H[i] >= lvl) if d == 1 else (L[i] <= lvl)  # noqa
            fill = lambda lvl: max(O[i], lvl) if d == 1 else min(O[i], lvl)  # noqa
            if not pos["tp1_hit"] and hit(pos["tp1"]):
                exit_leg(pos, TP1_FRAC, fill(pos["tp1"]), "TP1")
                pos["tp1_hit"] = True
            if pos["tp1_hit"] and not pos["tp2_hit"] and hit(pos["tp2"]):
                exit_leg(pos, TP2_FRAC, fill(pos["tp2"]), "TP2")
                pos["tp2_hit"] = True
            if pos["qty"] <= 1e-9:
                finalize(pos, idx[i], i)
                pos = None

    if pos is not None:  # still open at end of data
        exit_leg(pos, None, C[-1], "End of data")
        finalize(pos, idx[-1], len(df) - 1)
    return trades


# ------------------------------------------------------------------ stats
def stats(t):
    if t.empty:
        return {}
    w, lo = t[t.pnl > 0], t[t.pnl <= 0]
    gp, gl = w.pnl.sum(), -lo.pnl.sum()
    n = len(t)
    r = t.r_multiple
    tstat = r.mean() / (r.std(ddof=1) / math.sqrt(n)) if n > 2 and r.std(ddof=1) > 0 else float("nan")
    pval = math.erfc(abs(tstat) / math.sqrt(2)) if not math.isnan(tstat) else float("nan")
    cum = t.sort_values("exit_date").pnl.cumsum()
    dd = (cum - np.maximum.accumulate(np.r_[0, cum.to_numpy()])[1:]).min()
    return {
        "Trades": n, "Win rate %": round(100 * len(w) / n, 1),
        "Net P&L (USDT)": round(t.pnl.sum(), 2), "Gross profit (USDT)": round(gp, 2),
        "Gross loss (USDT)": round(-gl, 2), "Profit factor": round(gp / gl, 2) if gl else float("inf"),
        "Avg win (USDT)": round(w.pnl.mean(), 2) if len(w) else 0,
        "Avg loss (USDT)": round(lo.pnl.mean(), 2) if len(lo) else 0,
        "Expectancy/trade (USDT)": round(t.pnl.mean(), 2), "Avg R-multiple": round(r.mean(), 3),
        "Best trade (USDT)": round(t.pnl.max(), 2), "Worst trade (USDT)": round(t.pnl.min(), 2),
        "Max drawdown (USDT)": round(dd, 2), "TP1 hit %": round(100 * t.tp1_hit.mean(), 1),
        "TP2 hit %": round(100 * t.tp2_hit.mean(), 1), "Avg bars held": round(t.bars.mean(), 1),
        "t-stat (R)": round(tstat, 2), "p-value (approx)": round(pval, 3),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_trades, report = [], []
    for name, sym in PAIRS.items():
        print(f"Fetching {sym} ...")
        d = fetch(sym)
        if d is None:
            report.append(dict(coin=name, pair=sym, first="-", last="-", days=0, status="NO DATA"))
            continue
        status = "OK" if len(d) >= SLOW_EMA + 50 else "too short for EMA200"
        report.append(dict(coin=name, pair=sym, first=d.index[0].date(), last=d.index[-1].date(),
                           days=len(d), status=status))
        all_trades += backtest(d, name)

    rep = pd.DataFrame(report)
    trades = pd.DataFrame(all_trades)
    out = ["# EMA 5/200 crossover backtest on Binance (daily, long+short)\n",
           f"Binance spot daily, from listing to latest | {CAPITAL_PER_TRADE:,} USDT per trade | "
           f"cost {COST_PER_SIDE*100:.2f}% per side | SL {SL_ATR} ATR, TP1 {TP1_ATR} ATR "
           f"({TP1_FRAC:.0%}), TP2 {TP2_ATR} ATR ({TP2_FRAC:.0%}), rest runs\n",
           "## Data report\n```\n" + rep.to_string(index=False) + "\n```\n"]
    if trades.empty:
        out.append("No trades generated (data download probably failed).")
    else:
        trades = trades.sort_values("exit_date").reset_index(drop=True)
        trades.to_csv(f"{OUT_DIR}/trades.csv", index=False)
        for title, sub in [("ALL", trades), ("LONG", trades[trades.side == "LONG"]),
                           ("SHORT", trades[trades.side == "SHORT"])]:
            s = stats(sub)
            if s:
                out.append(f"## {title} trades\n```\n" + pd.Series(s).to_string() + "\n```\n")
        rows = []
        for sym, g in trades.groupby("symbol"):
            s = stats(g)
            rows.append(dict(coin=sym, trades=s["Trades"], win_pct=s["Win rate %"],
                             net_pnl=s["Net P&L (USDT)"], profit_factor=s["Profit factor"],
                             avg_R=s["Avg R-multiple"]))
        per = pd.DataFrame(rows).sort_values("net_pnl", ascending=False)
        per.to_csv(f"{OUT_DIR}/per_coin.csv", index=False)
        out.append("## Per coin\n```\n" + per.to_string(index=False) + "\n```\n")
        out.append("## Exit reasons\n```\n" + trades.groupby("exit_reason").agg(
            trades=("pnl", "size"), net_pnl=("pnl", "sum"), avg_pnl=("pnl", "mean")).round(2).to_string() + "\n```\n")
        out.append("## Net P&L by year (by exit date)\n```\n" +
                   trades.groupby(pd.to_datetime(trades.exit_date).dt.year).pnl.agg(["size", "sum"])
                   .rename(columns={"size": "trades", "sum": "net_pnl"}).round(2).to_string() + "\n```\n")
        cum = trades.pnl.cumsum()
        plt.figure(figsize=(10, 5))
        plt.plot(pd.to_datetime(trades.exit_date), cum)
        plt.title("Cumulative net P&L (USDT), all stocks, closed trades")
        plt.grid(alpha=.3)
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/equity_curve.png", dpi=120)
        out.append("\n**Reading the result:** an edge needs profit factor clearly above 1, positive "
                   "average R, and a small p-value (< 0.05) with a decent number of trades. "
                   "Win rate alone says little; trend systems usually win 30-45% of the time.\n")

    text = "\n".join(out)
    print(text)
    with open(f"{OUT_DIR}/summary.md", "w") as f:
        f.write(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text)


if __name__ == "__main__":
    main()
