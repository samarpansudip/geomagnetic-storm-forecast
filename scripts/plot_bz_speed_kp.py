"""Show how Bz and solar wind speed together relate to storms, 1998-2014."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/processed/omni_hourly.csv", index_col="time", parse_dates=True)
train = df.loc["1998":"2014"].dropna(subset=["Bz", "speed", "kp"])

bz_labels = ["below -10", "-10 to -5", "-5 to 0", "0 to 5", "above 5"]
speed_labels = ["below 400", "400-500", "500-600", "600-700", "above 700"]

bz_group = pd.cut(train["Bz"], bins=[-200, -10, -5, 0, 5, 200], labels=bz_labels)
speed_group = pd.cut(train["speed"], bins=[0, 400, 500, 600, 700, 3000], labels=speed_labels)
is_storm = train["kp"] >= 4.5

groups = is_storm.groupby([bz_group, speed_group], observed=False)
storm_percent = groups.mean().unstack() * 100
hours = groups.size().unstack()

print("Storm hours (%):")
print(storm_percent.round(1).to_string())
print("\nNumber of hours in each group:")
print(hours.to_string())

fig, ax = plt.subplots(figsize=(8, 6))
image = ax.imshow(storm_percent, cmap="Blues", vmin=0, vmax=100)
fig.colorbar(image, label="Hours with a storm (%)")

for row in range(5):
    for col in range(5):
        value = storm_percent.iloc[row, col]
        color = "white" if value > 50 else "black"
        ax.text(col, row, f"{value:.0f}", ha="center", va="center", color=color)

ax.set_xticks(range(5), speed_labels)
ax.set_yticks(range(5), bz_labels)
ax.set_xlabel("Solar wind speed (km/s)")
ax.set_ylabel("Bz (nT)")
ax.set_title("Storm hours (Kp >= 5-) by Bz and speed, 1998-2014")
fig.tight_layout()

Path("report/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("report/figures/bz_speed_kp.png", dpi=150)
print("\nSaved report/figures/bz_speed_kp.png")