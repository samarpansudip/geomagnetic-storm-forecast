"""Explain the storm models with SHAP on 2015-2019: which inputs matter?"""

import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd

HORIZONS = [3, 6, 12, 24]

features = pd.read_csv("data/processed/features.csv", index_col="time", parse_dates=True)
valid = features.loc["2015":"2019"]


def group_name(column):
    """Put similar inputs in one group, because they share the same information."""
    if column.startswith("vbs"):
        return "Speed x southward Bz"
    if column.startswith(("Bz", "By", "B_")):
        return "Magnetic field"
    if column.startswith("speed"):
        return "Wind speed"
    if column.startswith(("density", "pressure")):
        return "Density and pressure"
    if column.startswith("kp_27d"):
        return "Kp 27 days before"
    if column.startswith("kp"):
        return "Recent Kp"
    if column == "f107_yesterday":
        return "Solar activity (F10.7)"
    return "Season and time of day"


shares = pd.DataFrame()
shap_3h = None
for h in HORIZONS:
    model = lgb.Booster(model_file=f"models/storm_{h}h.txt")
    X = valid[model.feature_name()]

    # One SHAP value per input and forecast. The last column is only the average.
    values = model.predict(X, pred_contrib=True)[:, :-1]
    shap = pd.DataFrame(values, index=X.index, columns=X.columns)
    if h == 3:
        shap_3h = shap

    # Add the inputs of one group first, then take the mean size
    size = shap.T.groupby(group_name).sum().T.abs().mean()
    shares[f"{h} h"] = size / size.sum() * 100

shares = shares.sort_values("3 h", ascending=False)
print("Share of the model's decision (%), validation 2015-2019:")
print(shares.round(1).to_string())
shares.round(1).to_csv("report/tables/shap_groups_validation.csv")

# Figure 1: the importance of each group at each forecast time
fig, ax = plt.subplots(figsize=(8, 5))
ax.imshow(shares, cmap="Blues", vmin=0, aspect="auto")
for row in range(shares.shape[0]):
    for col in range(shares.shape[1]):
        value = shares.iloc[row, col]
        color = "white" if value > shares.to_numpy().max() / 2 else "black"
        ax.text(col, row, f"{value:.0f}%", ha="center", va="center", color=color)
ax.set_xticks(range(len(HORIZONS)), shares.columns)
ax.set_yticks(range(len(shares)), shares.index)
ax.set_xlabel("Hours ahead")
ax.set_title("What the storm model uses (SHAP share)")
fig.tight_layout()
fig.savefig("report/figures/shap_groups.png", dpi=150)

# Figure 2: physics check. Above zero means "raises the storm chance".
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
labels = {"vbs_mean_3h": "Mean speed x southward Bz, last 3 h (mV/m)",
          "Bz_min_3h": "Lowest Bz, last 3 h (nT)",
          "speed_last": "Last wind speed (km/s)"}
for ax, (column, label) in zip(axes, labels.items()):
    ax.scatter(valid[column], shap_3h[column], s=4, alpha=0.3, color="tab:blue")
    ax.axhline(0, color="gray", linewidth=1)
    ax.set_xlabel(label)
axes[0].set_ylabel("SHAP value (3 h ahead)")
fig.tight_layout()
fig.savefig("report/figures/shap_physics.png", dpi=150)
print("\nSaved report/figures/shap_groups.png and shap_physics.png")

# All Bz inputs together, 3 h ahead. SHAP splits the effect of Bz between many
# similar inputs, so one input alone can mislead.
bz_inputs = [c for c in shap_3h.columns if c.startswith(("Bz", "vbs"))]
table = pd.read_csv("data/processed/forecast_table.csv", index_col="time", parse_dates=True)
model = lgb.Booster(model_file="models/storm_3h.txt")
check = pd.DataFrame({
    "bz_shap": shap_3h[bz_inputs].sum(axis=1),
    "mean_chance_%": model.predict(valid[model.feature_name()]) * 100,
    "real_storms_%": table["storm_in_3h"].reindex(valid.index) * 100.0,
})
bz_group = pd.cut(valid["Bz_min_3h"], bins=[-200, -10, -5, -2, 0, 3, 200],
                  labels=["below -10", "-10 to -5", "-5 to -2", "-2 to 0", "0 to 3", "above 3"])
bz_table = check.groupby(bz_group, observed=False).mean()
bz_table["forecasts"] = check.groupby(bz_group, observed=False).size()
print("\nAll Bz inputs together, by the lowest Bz of the last 3 h (nT):")
print(bz_table.round(2).to_string())
bz_table.round(3).to_csv("report/tables/shap_bz_validation.csv")
