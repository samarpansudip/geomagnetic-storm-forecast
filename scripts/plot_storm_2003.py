"""Plot the October 2003 storm: Bz, density and Kp."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/processed/omni_hourly.csv", index_col="time", parse_dates=True)
storm = df.loc["2003-10-28":"2003-11-01"]

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

axes[0].plot(storm.index, storm["Bz"], color="tab:blue")
axes[0].axhline(0, color="gray", linewidth=1)
axes[0].set_ylabel("Bz (nT)")
axes[0].set_title("Geomagnetic storm of October 2003")

axes[1].plot(storm.index, storm["density"], color="tab:green", marker=".")
axes[1].set_ylabel("Density (per cm3)")

axes[2].step(storm.index, storm["kp"], where="post", color="tab:red")
axes[2].axhline(4.5, color="gray", linestyle="--")
axes[2].set_ylabel("Kp")
axes[2].set_xlabel("Time (UTC)")

fig.autofmt_xdate()
fig.tight_layout()

Path("report/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("report/figures/storm_2003.png", dpi=150)
print("Saved report/figures/storm_2003.png")