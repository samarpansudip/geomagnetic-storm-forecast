"""What did the frozen models forecast during the May 2024 storm?"""

import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd

START, END = "2024-05-09", "2024-05-13"
COLORS = {3: "tab:blue", 24: "tab:orange"}

df = pd.read_csv("data/processed/omni_hourly.csv", index_col="time", parse_dates=True)
features = pd.read_csv("data/processed/features.csv", index_col="time", parse_dates=True)
limits = pd.read_csv("report/tables/alarm_limits.csv").set_index(["hours_ahead", "name"])["limit"]

hourly = df.loc[START:END]
result = pd.DataFrame({"kp_real": hourly["kp"][hourly.index.hour % 3 == 0]})

for h in COLORS:
    # A forecast for 18:00 made 3 hours ahead uses the inputs of 15:00
    X = features.loc[result.index - pd.Timedelta(hours=h)]
    kp_model = lgb.Booster(model_file=f"models/kp_{h}h.txt")
    storm_model = lgb.Booster(model_file=f"models/storm_{h}h.txt")
    result[f"kp_{h}h"] = kp_model.predict(X[kp_model.feature_name()])
    result[f"chance_{h}h"] = storm_model.predict(X[storm_model.feature_name()])
    result[f"alarm_{h}h"] = result[f"chance_{h}h"] >= limits[(h, "F1")]

print(result.round(2).to_string())
result.round(3).to_csv("report/tables/storm_2024_forecasts.csv")

fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

axes[0].plot(hourly.index, hourly["Bz"], color="black", linewidth=1)
axes[0].axhline(0, color="gray", linewidth=1)
axes[0].set_ylabel("Bz (nT)")
axes[0].set_title("Geomagnetic storm of May 2024: real values and forecasts")

axes[1].step(result.index, result["kp_real"], where="post", color="black", label="Real Kp")
for h, color in COLORS.items():
    axes[1].step(result.index, result[f"kp_{h}h"], where="post", color=color,
                 label=f"Forecast {h} h before")
axes[1].axhline(4.5, color="gray", linestyle="--")
axes[1].set_ylabel("Kp")
axes[1].legend()

for h, color in COLORS.items():
    axes[2].step(result.index, result[f"chance_{h}h"] * 100, where="post", color=color,
                 label=f"Chance {h} h before")
    axes[2].axhline(limits[(h, "F1")] * 100, color=color, linestyle=":",
                    label=f"Alarm limit {h} h")
axes[2].set_ylabel("Storm chance (%)")
axes[2].set_xlabel("Time (UTC)")
axes[2].legend(loc="upper left")

fig.autofmt_xdate()
fig.tight_layout()
fig.savefig("report/figures/storm_2024.png", dpi=150)
print("\nSaved report/figures/storm_2024.png")
