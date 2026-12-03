import position_pnl as p

args = (p.DEFAULT_STRADDLES_PATH, "data/options_historical_data_full.parquet",
        p.DEFAULT_SIGNAL_PATH, "data/raw_closes.csv")
original = p.quote_leg

def mid_only(*a):
    prices, modelled = original(*a)
    return {k: (v[1], v[1], v[1]) for k, v in prices.items()}, modelled

_, net = p.run_position_level_backtest(*args)
p.quote_leg = mid_only
_, gross = p.run_position_level_backtest(*args)

net["gross_pnl"] = gross["total_pnl"]
net["cost"] = net["gross_pnl"] - net["total_pnl"]

print(net[["gross_pnl", "cost", "total_pnl"]].sum().round(0))
print(net.groupby("close_reason")[["gross_pnl", "cost", "total_pnl"]].sum().round(0))
print(net[["entry_date", "close_date", "num_components", "gross_pnl", "cost"]].round(0).to_string())