"""Score two simple baselines on the validation years (2015-2019)."""

from pathlib import Path

import pandas as pd

HORIZONS = [3, 6, 12, 24]
STORM_LIMIT = 4.5

table = pd.read_csv("data/processed/forecast_table.csv", index_col="time", parse_dates=True)
train = table[table["split"] == "train"]
valid = table[table["split"] == "validation"]


def score(true_kp, predicted_kp):
    """Compare predicted Kp with true Kp, as numbers and as storm yes/no."""
    error = predicted_kp - true_kp
    true_storm = true_kp >= STORM_LIMIT
    alarm = predicted_kp >= STORM_LIMIT

    hits = (alarm & true_storm).sum()
    misses = (~alarm & true_storm).sum()
    false_alarms = (alarm & ~true_storm).sum()
    quiet = (~alarm & ~true_storm).sum()

    recall = hits / (hits + misses)
    false_alarm_rate = false_alarms / (false_alarms + quiet)
    alarms = hits + false_alarms
    return {
        "MAE": error.abs().mean(),
        "RMSE": (error**2).mean() ** 0.5,
        "accuracy": (hits + quiet) / len(true_kp),
        "precision": hits / alarms if alarms > 0 else float("nan"),
        "recall": recall,
        "TSS": recall - false_alarm_rate,
    }


rows = []
for h in HORIZONS:
    target = f"kp_in_{h}h"

    # Baseline 1, persistence: the future Kp equals the last known Kp
    persistence = valid["kp_known"]

    # Baseline 2, climatology: the usual Kp for this month, from training years only
    target_month_train = (train.index + pd.Timedelta(hours=h)).month
    target_month_valid = (valid.index + pd.Timedelta(hours=h)).month
    monthly_mean = train[target].groupby(target_month_train).mean()
    climatology = pd.Series(monthly_mean.loc[target_month_valid].values, index=valid.index)

    rows.append({"hours_ahead": h, "model": "persistence", **score(valid[target], persistence)})
    rows.append({"hours_ahead": h, "model": "climatology", **score(valid[target], climatology)})

results = pd.DataFrame(rows).round(3)
storm_share = valid["storm_in_3h"].mean() * 100

print(f"Validation 2015-2019: {len(valid)} forecasts, {storm_share:.1f}% are storms\n")
print(results.to_string(index=False))

print("\nTraining mean Kp in each month:")
print(train["kp_in_3h"].groupby((train.index + pd.Timedelta(hours=3)).month).mean().round(2).to_string())

Path("report/tables").mkdir(parents=True, exist_ok=True)
results.to_csv("report/tables/baselines_validation.csv", index=False)
print("\nSaved report/tables/baselines_validation.csv")