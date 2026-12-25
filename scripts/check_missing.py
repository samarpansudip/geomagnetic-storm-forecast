import pandas as pd

df = pd.read_csv("data/processed/omni_hourly.csv", index_col="time", parse_dates=True)
train = df.loc["1998":"2014"]
storm = train["kp"] >= 5

quiet_missing = train.loc[~storm, "density"].isna().mean() * 100
storm_missing = train.loc[storm, "density"].isna().mean() * 100

print(f"Density missing in quiet hours: {quiet_missing:.1f}%")
print(f"Density missing in storm hours: {storm_missing:.1f}%")