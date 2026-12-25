"""Build the forecast table: what we know now, and the Kp we want to predict."""

import pandas as pd

HORIZONS = [3, 6, 12, 24]  # hours ahead
STORM_LIMIT = 4.5          # between Kp 4+ (4.3) and Kp 5- (4.7)

df = pd.read_csv("data/processed/omni_hourly.csv", index_col="time", parse_dates=True)

# shift() counts rows, so every row must be exactly one hour after the last one
steps = df.index.to_series().diff().dropna()
assert (steps == pd.Timedelta(hours=1)).all(), "The hourly data has a gap"

table = pd.DataFrame(index=df.index)
table["kp_known"] = df["kp"].shift(1)  # the last finished Kp block

for h in HORIZONS:
    future_kp = df["kp"].shift(-h)
    table[f"kp_in_{h}h"] = future_kp
    table[f"storm_in_{h}h"] = future_kp >= STORM_LIMIT

# One forecast every 3 hours, at the start of each Kp block
table = table[table.index.hour % 3 == 0]


def split_name(times):
    """Give the split of each time: train, validation or test."""
    return pd.cut(times.year, bins=[1997, 2014, 2019, 2025],
                  labels=["train", "validation", "test"]).astype(str)


# Drop the rows where the forecast target falls in the next split
table["split"] = split_name(table.index)
target_split = split_name(table.index + pd.Timedelta(hours=max(HORIZONS)))
table = table[table["split"] == target_split].dropna()

table.to_csv("data/processed/forecast_table.csv")

print("Rows in each split:")
print(table["split"].value_counts(sort=False).to_string())

train = table[table["split"] == "train"]
kp = train["kp_in_3h"]
print("\nTraining blocks with Kp >= 5.0 (old rule):", (kp >= 5).sum())
print("Training blocks with Kp >= 5- (new rule):", train["storm_in_3h"].sum())
print(f"Storm share in training: {train['storm_in_3h'].mean() * 100:.1f}%")

print("\nCheck by eye, 29 October 2003:")
columns = ["kp_known", "kp_in_3h", "storm_in_3h", "kp_in_24h"]
print(train.loc["2003-10-29", columns].to_string()) 