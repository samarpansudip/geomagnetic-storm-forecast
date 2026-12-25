"""Test for leakage: change the future and check that the inputs stay the same."""

import pandas as pd

from make_features import build_features

df = pd.read_csv("data/processed/omni_hourly.csv", index_col="time", parse_dates=True)
df = df.loc["2003"].astype(float)
original = build_features(df)

# Forecast times to test: every 3-hour step over ten days
times = pd.date_range("2003-10-25", "2003-11-03 21:00", freq="3h", tz="UTC")

for now in times:
    changed = df.copy()
    changed.loc[now:] = -12345.0  # destroy everything from "now" on
    inputs = build_features(changed).loc[now]
    pd.testing.assert_series_equal(inputs, original.loc[now])

print(f"Passed: {len(times)} forecast times, no input uses the future.")
