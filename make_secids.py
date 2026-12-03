import pandas as pd

df = pd.read_parquet("data/options_historical_data_full.parquet", columns=["secid", "ticker"])
ids = df["secid"].drop_duplicates().astype(int)
ids.to_csv("data/secids.txt", index=False, header=False)
print(len(ids))