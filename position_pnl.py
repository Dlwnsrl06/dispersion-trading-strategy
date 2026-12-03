"""
position_pnl.py

Real position-level P&L for the dispersion trade: short one index (SPY)
ATM straddle, long a vega-matched basket of component ATM straddles,
held from entry to whichever comes first -- the z-score exit signal
firing, or the entered contracts' own expiry. Contracts are NOT rolled
if the signal remains active past expiry (per project decision); the
position simply closes at expiry and waits for the next distinct entry
signal in signal_history.csv.

This replaces backtest.py's notional-scaled correlation-spread proxy
with an actual option position, priced from real strikes and bid/ask
in atm_straddles.parquet rather than a synthetic notional times the
daily change in a correlation number.

Data constraint this module works around: options_historical_data_full.csv
was extracted from WRDS with a 20-40 day DTE filter, so any single
(ticker, exdate) contract has real market quotes only while its DTE is
between 21 and 39 -- roughly the middle three weeks of its life. There
are no quotes anywhere near actual expiry for any contract. Positions
held into this "dark zone" (DTE < 21) are marked using Black-Scholes
with the last observed market IV for that leg, consistent with how this
project already treats BS as a quoting convention rather than a
dynamics model (see black_scholes.py's docstring). At actual expiry, no
model is needed at all: settlement is pure intrinsic value from the
expiry-date spot price, which is model-free.

Entry and exit-by-signal transactions are costed using real bid-ask
spreads (sell short legs at bid, buy long legs at offer, reversed on
exit), unlike backtest.py's flat 5bps assumption. Expiry settlement has
no bid-ask cost, since it's a clearinghouse settlement, not a market
transaction.

Performance note: quote lookups are pre-indexed into plain dicts once
at startup (build_straddle_lookup), rather than filtering the full
straddle table on every leg/day/trade. With ~100+ legs per trade,
~20-30 days per trade, and 36 trades, the naive filter-per-lookup
approach meant hundreds of thousands of full-table scans over a
1.44M-row table; the dict-based lookups turn each of those into an O(1)
operation instead.
"""

import argparse

import numpy as np
import pandas as pd

import config
from black_scholes import bs_price, bs_vega
from correlation_snapshot import normalize_active_weights
from historical_correlation_series import (
    DEFAULT_STRADDLES_PATH,
    DEFAULT_WEIGHTS_PATH,
    _quarter_for_date,
    load_price_history,
    load_quarterly_weights,
)

DEFAULT_SIGNAL_PATH = "data/signal_history.csv"
DEFAULT_OUTPUT_PATH = "data/position_pnl_daily.csv"
DEFAULT_TRADES_OUTPUT_PATH = "data/position_pnl_trades.csv"


def load_raw_straddles(path=DEFAULT_STRADDLES_PATH):
    """
    Full straddle quote table -- strikes, bid, offer, IV for both legs --
    needed for actual position pricing. Unlike load_atm_iv_by_date() in
    historical_correlation_series.py, which collapses each leg to one
    averaged IV number for the correlation calculation, this keeps
    everything needed to actually enter and mark a real position.
    """
    df = pd.read_parquet(path)
    df["ticker"] = df["ticker"].astype("string")
    df["dte"] = (df["exdate"] - df["date"]).dt.days
    return df


def build_straddle_lookup(straddles):
    """
    One-time O(n) pass building the two lookup structures the whole
    simulation runs on. quote_by_key gives O(1) access to a specific
    contract's quote on a specific day (used by mark_leg and
    entry_exit_cashflow). by_ticker_date gives fast access to every
    exdate available for a ticker on a given day (used by
    select_entry_contract), instead of filtering the full table each time.
    """
    quote_by_key = {}
    for row in straddles.itertuples(index=False):
        quote_by_key[(row.ticker, row.exdate, row.date)] = row

    by_ticker_date = {
        key: group for key, group in straddles.groupby(["ticker", "date"], sort=False)
    }

    return quote_by_key, by_ticker_date


def get_trade_windows(signal_path=DEFAULT_SIGNAL_PATH):
    """
    Identify each entry date and the date the z-score signal would
    naturally exit, from signal.py's binary position column. The
    signal-exit date is an upper bound on how long the REAL position is
    held -- the actual close may come earlier if the entered contracts
    expire first (this project does not roll).
    """
    df = pd.read_csv(signal_path, parse_dates=["date"]).set_index("date").sort_index()
    position = df["position"]
    entries = df.index[(position == 1) & (position.shift(1).fillna(0) == 0)]

    trades = []
    for entry_date in entries:
        after_entry = position.loc[entry_date:]
        exit_candidates = after_entry.index[after_entry == 0]
        signal_exit_date = exit_candidates[0] if len(exit_candidates) else df.index[-1]
        trades.append((entry_date, signal_exit_date))
    return trades


def select_entry_contract(by_ticker_date, ticker, entry_date, target_dte):
    """
    Pick the exdate closest to target_dte for this ticker on entry_date --
    the same rule load_atm_iv_by_date() applies -- so the contract
    actually traded matches what the correlation/signal calc assumed.
    """
    day_rows = by_ticker_date.get((ticker, entry_date))
    if day_rows is None:
        return None
    day_rows = day_rows[
        day_rows["dte"].between(config.MIN_DAYS_TO_EXPIRY, config.MAX_DAYS_TO_EXPIRY)
    ]
    if day_rows.empty:
        return None
    idx = (day_rows["dte"] - target_dte).abs().idxmin()
    return day_rows.loc[idx]


def leg_vega(row, S, r):
    T = row["dte"] / 365
    call_vega = bs_vega(S, row["call_strike"], T, r, row["call_iv"])
    put_vega = bs_vega(S, row["put_strike"], T, r, row["put_iv"])
    return call_vega + put_vega


def build_position(by_ticker_date, price_history, weights_by_quarter, entry_date, min_components=50):
    """
    Assembles one trade's legs at entry: select the index contract,
    select each component's contract, drop components with no usable
    entry quote and renormalize (same convention correlation_snapshot.py
    already uses), then vega-match component sizing against the index.

    Returns a dict with 'index' (one leg dict) and 'components' (list of
    leg dicts), or None if the day can't assemble a usable basket.
    """
    quarter = _quarter_for_date(entry_date)
    base_weights = weights_by_quarter.get(quarter)
    if not base_weights:
        return None

    target_dte = config.REALIZED_LOOKBACK_DAYS

    if entry_date not in price_history.index:
        return None
    S_index = price_history.loc[entry_date, config.INDEX_TICKER]
    index_row = select_entry_contract(by_ticker_date, config.INDEX_TICKER, entry_date, target_dte)
    if index_row is None or pd.isna(S_index):
        return None

    entry_rows = {}
    for ticker in base_weights:
        if ticker not in price_history.columns or pd.isna(price_history.loc[entry_date, ticker]):
            continue
        row = select_entry_contract(by_ticker_date, ticker, entry_date, target_dte)
        if row is not None:
            entry_rows[ticker] = row

    if len(entry_rows) < min_components:
        return None

    _, active_weights, _ = normalize_active_weights(entry_rows, base_weights)

    index_vega = leg_vega(index_row, S_index, config.RISK_FREE_RATE)
    if index_vega <= 0:
        return None

    index_leg = {
        "ticker": config.INDEX_TICKER,
        "exdate": index_row["exdate"],
        "call_strike": index_row["call_strike"],
        "put_strike": index_row["put_strike"],
        "units": 1.0,
        "side": "short",
        "call_iv": index_row["call_iv"],
        "put_iv": index_row["put_iv"],
        "call_half": (index_row["call_offer"] - index_row["call_bid"]) / 2,
        "put_half": (index_row["put_offer"] - index_row["put_bid"]) / 2,
    }

    component_legs = []
    for ticker, weight in active_weights.items():
        row = entry_rows[ticker]
        S_i = price_history.loc[entry_date, ticker]
        comp_vega = leg_vega(row, S_i, config.RISK_FREE_RATE)
        if comp_vega <= 0:
            continue
        target_dollar_vega = weight * index_vega
        units = target_dollar_vega / comp_vega
        component_legs.append({
            "ticker": ticker,
            "exdate": row["exdate"],
            "call_strike": row["call_strike"],
            "put_strike": row["put_strike"],
            "units": units,
            "side": "long",
            "call_iv": row["call_iv"],
            "put_iv": row["put_iv"],
            "call_half": (row["call_offer"] - row["call_bid"]) / 2,
            "put_half": (row["put_offer"] - row["put_bid"]) / 2,
        })

    if not component_legs:
        return None

    return {"index": index_leg, "components": component_legs}


def load_raw_prices(path):
    """Unadjusted closes. Columns: date, ticker, close, cfadj."""
    df = pd.read_csv(path, parse_dates=["date"])
    close = df.pivot(index="date", columns="ticker", values="close").sort_index()
    cfadj = df.pivot(index="date", columns="ticker", values="cfadj").sort_index()
    return close, cfadj


def load_contract_quotes(options_path, positions):
    """Quotes for the exact contracts held, keyed by strike."""
    legs = [l for p in positions for l in [p["index"]] + p["components"]]
    df = pd.read_parquet(options_path, filters=[("ticker", "in", sorted({l["ticker"] for l in legs}))])
    df = df[df["exdate"].isin({l["exdate"] for l in legs}) & (df["best_bid"] <= df["best_offer"])]
    return {(r.ticker, r.exdate, r.cp_flag, r.strike_price, r.date): r for r in df.itertuples(index=False)}


def quote_leg(quotes, leg, date, close, cfadj, entry_date):
    """Return {"C": (bid, mid, offer), "P": (...)} per entry-date contract, and a BS flag."""
    t = leg["ticker"]
    split = cfadj.at[date, t] / cfadj.at[entry_date, t]
    S = close.at[date, t] * split          # spot in entry-date share terms
    T = (leg["exdate"] - date).days / 365
    out, modelled = {}, False
    for cp, name in (("C", "call"), ("P", "put")):
        K = leg[name + "_strike"]
        if T <= 0:
            v = max(S - K, 0.0) if cp == "C" else max(K - S, 0.0)
            out[cp] = (v, v, v)
            continue
        # after a split the listed strikes are rescaled, so use the model
        q = quotes.get((t, leg["exdate"], cp, K, date)) if np.isclose(split, 1) else None
        if q is not None:
            if q.impl_volatility > 0:
                leg[name + "_iv"] = q.impl_volatility
            mid = (q.best_bid + q.best_offer) / 2
            leg[name + "_half"] = (q.best_offer - q.best_bid) / 2
            out[cp] = (q.best_bid, mid, q.best_offer)
        else:
            mid = bs_price(S, K, T, config.RISK_FREE_RATE, leg[name + "_iv"], name)
            half = min(leg[name + "_half"], mid)
            out[cp] = (mid - half, mid, mid + half)
            modelled = True
    return out, modelled


def simulate_trade(quotes, position, close, cfadj, entry_date, signal_exit_date, trade_id):
    legs = [position["index"]] + position["components"]
    expiry = min(l["exdate"] for l in legs)
    end = min(signal_exit_date, expiry)
    dates = close.loc[entry_date:end].index
    rows, prev = [], 0.0
    for i, date in enumerate(dates):
        mid_value = trade_value = 0.0
        modelled = False
        for leg in legs:
            sign = -1 if leg["side"] == "short" else 1
            px, m = quote_leg(quotes, leg, date, close, cfadj, entry_date)
            modelled |= m
            for bid, mid, offer in px.values():
                mid_value += sign * leg["units"] * mid
                # price paid to open (first day) or received to close (last day)
                buying = (sign == 1) == (i == 0)
                trade_value += sign * leg["units"] * (offer if buying else bid)
        if i == 0:
            entry_value = trade_value
            pnl, prev = mid_value - entry_value, mid_value
        elif i == len(dates) - 1:
            pnl = trade_value - prev
        else:
            pnl, prev = mid_value - prev, mid_value
        rows.append({"date": date, "trade_id": trade_id, "daily_pnl": pnl, "in_dark_zone": modelled})
    summary = {
        "trade_id": trade_id, "entry_date": entry_date, "close_date": dates[-1],
        "close_reason": "contract_expiry" if expiry <= signal_exit_date else "signal_exit",
        "num_components": len(position["components"]),
        "total_pnl": sum(r["daily_pnl"] for r in rows),
    }
    return rows, summary


def run_position_level_backtest(straddles_path, options_path, signal_path, price_path,
                                min_components=50, notional=1_000_000):
    _, by_ticker_date = build_straddle_lookup(load_raw_straddles(straddles_path))
    close, cfadj = load_raw_prices(price_path)
    weights = load_quarterly_weights(DEFAULT_WEIGHTS_PATH)
    by_quarter = {q: dict(zip(g["ticker"], g["weight"])) for q, g in weights.groupby("quarter")}

    built = []
    for entry, exit_ in get_trade_windows(signal_path):
        pos = build_position(by_ticker_date, close, by_quarter, entry, min_components)
        if pos is None:
            print(f"{entry.date()}: skipped")
            continue
        # scale to a fixed index notional per trade
        scale = notional / close.at[entry, config.INDEX_TICKER]
        for leg in [pos["index"]] + pos["components"]:
            leg["units"] *= scale
        built.append((entry, exit_, pos))

    quotes = load_contract_quotes(options_path, [p for _, _, p in built])
    rows, trades = [], []
    for n, (entry, exit_, pos) in enumerate(built, 1):
        r, s = simulate_trade(quotes, pos, close, cfadj, entry, exit_, n)
        rows += r
        trades.append(s)
    return pd.DataFrame(rows), pd.DataFrame(trades)


def summarize(daily_df, trades_df, signal_path, notional=1_000_000):
    all_dates = pd.read_csv(signal_path, parse_dates=["date"])["date"]
    pnl = daily_df.groupby("date")["daily_pnl"].sum().reindex(all_dates, fill_value=0.0)
    cum = pnl.cumsum()
    dd = (cum - cum.cummax().clip(lower=0)).min()
    print(f"Total P&L: {cum.iloc[-1]:,.0f}")
    print(f"Trades: {len(trades_df)}, win rate: {(trades_df.total_pnl > 0).mean():.1%}")
    print(f"Sharpe (all days): {pnl.mean() / pnl.std() * np.sqrt(252):.2f}")
    print(f"Max drawdown: {dd:,.0f} ({dd / notional:.1%} of notional)")
    print(f"Days with any modelled mark: {daily_df.in_dark_zone.mean():.1%}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--straddles-path", default=DEFAULT_STRADDLES_PATH)
    p.add_argument("--options-path", default="data/options_historical_data_full.parquet")
    p.add_argument("--signal-path", default=DEFAULT_SIGNAL_PATH)
    p.add_argument("--price-path", required=True, help="unadjusted closes with cfadj")
    a = p.parse_args()
    daily, trades = run_position_level_backtest(a.straddles_path, a.options_path, a.signal_path, a.price_path)
    daily.to_csv(DEFAULT_OUTPUT_PATH, index=False)
    trades.to_csv(DEFAULT_TRADES_OUTPUT_PATH, index=False)
    summarize(daily, trades, a.signal_path)


if __name__ == "__main__":
    main()