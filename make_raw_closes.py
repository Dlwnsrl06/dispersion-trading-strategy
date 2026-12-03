import pandas as pd

ids = pd.read_parquet("data/options_historical_data_full.parquet",
                      columns=["secid", "ticker"]).drop_duplicates()
px = pd.read_csv("data/secprd.csv")
px.columns = px.columns.str.lower()
px = px.drop(columns="ticker")   # use the ticker labels from the options file
px["date"] = pd.to_datetime(px["date"])
px["close"] = px["close"].abs()

df = px.merge(ids, on="secid").drop_duplicates(["date", "ticker"])
wide = df.pivot(index="date", columns="ticker", values=["close", "cfadj"]).ffill()
out = wide.stack("ticker", future_stack=True).dropna().reset_index()
out.to_csv("data/raw_closes.csv", index=False)

print(out[out.ticker.isin(["SPY", "NVDA"])].groupby("ticker").head(1))