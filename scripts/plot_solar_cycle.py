"""Compare solar activity (F10.7) with storm hours per year, 1998-2014."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/processed/omni_hourly.csv", index_col="time", parse_dates=True)
train = df.loc["1998":"2014"]

year = train.index.year
yearly = pd.DataFrame()
yearly["f107"] = train["f107"].groupby(year).mean()
yearly["speed"] = train["speed"].groupby(year).mean()
yearly["storm_hours"] = (train["kp"] >= 4.5).groupby(year).sum()

print(yearly.round(1).to_string())

fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

axes[0].plot(yearly.index, yearly["f107"], color="tab:orange", marker="o")
axes[0].set_ylabel("F10.7 (sfu)")
axes[0].set_title("Solar cycle and geomagnetic storms, 1998-2014")

axes[1].plot(yearly.index, yearly["speed"], color="tab:blue", marker="o")
axes[1].set_ylabel("Mean speed (km/s)")

axes[2].bar(yearly.index, yearly["storm_hours"], color="tab:red")
axes[2].set_ylabel("Storm hours (Kp >= 5-)")
axes[2].set_xlabel("Year")
axes[2].set_xticks(range(1998, 2015, 2))

fig.tight_layout()

Path("report/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("report/figures/solar_cycle.png", dpi=150)
print("\nSaved report/figures/solar_cycle.png")