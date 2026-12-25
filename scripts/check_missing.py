import pandas as pd

# Load the data and keep only the training years
df = pd.read_csv("data/processed/omni_hourly.csv", index_col="time", parse_dates=True)
train = df.loc["1998":"2014"]

# Mark storm hours and extreme storm hours
storm = train["kp"] >= 4.5
extreme = train["kp"] >= 8

# Percentage of missing density in each group
quiet_missing = train.loc[~storm, "density"].isna().mean() * 100
storm_missing = train.loc[storm, "density"].isna().mean() * 100
extreme_missing = train.loc[extreme, "density"].isna().mean() * 100

print(f"Density missing in quiet hours: {quiet_missing:.1f}%")
print(f"Density missing in storm hours: {storm_missing:.1f}%")
print(f"Density missing in extreme hours: {extreme_missing:.1f}%")
print("Number of extreme hours:", extreme.sum())

# Is the magnetic field (Bz) safer in extreme storms?
bz_missing = train.loc[extreme, "Bz"].isna().mean() * 100
print(f"Bz missing in extreme hours: {bz_missing:.1f}%")

# On which dates is density missing in extreme storms?
gaps = train.loc[extreme & train["density"].isna()]
print("Missing density hours per date:")
print(gaps.index.strftime("%Y-%m-%d").value_counts())