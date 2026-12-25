"""Can the model see a NEW storm coming? Score only forecasts made in quiet times."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HORIZONS = [3, 6, 12, 24]
STORM_LIMIT = 4.5

data = pd.read_csv("data/processed/storm_chances.csv", index_col="time", parse_dates=True)

# Keep only the forecasts where the last known Kp is below storm level
quiet_now = data[data["kp_known"] < STORM_LIMIT]
tune = quiet_now[quiet_now["split"] == "train"]  # 2012-2014, to choose the limits
valid = quiet_now[quiet_now["split"] == "validation"]  # 2015-2019, to score


def f1_score(storm, alarm):
    """One number that balances precision and recall."""
    return 2 * (alarm & storm).sum() / (alarm.sum() + storm.sum())


rows = []
for h in HORIZONS:
    storm_tune, storm = tune[f"storm_{h}h"], valid[f"storm_{h}h"]

    # "Kp rule" is a simple rival: alarm when the last Kp is already a bit high
    for name, column in [("Kp rule", "kp_known"), ("LightGBM", f"chance_{h}h")]:
        limits = np.unique(tune[column].round(2))
        scores = [f1_score(storm_tune, tune[column] >= x) for x in limits]
        limit = limits[int(np.argmax(scores))]

        alarm = valid[column] >= limit
        hits = (alarm & storm).sum()
        false_alarms = (alarm & ~storm).sum()
        rows.append({
            "hours_ahead": h,
            "model": name,
            "limit": limit,
            "storms": storm.sum(),
            "alarms": alarm.sum(),
            "precision": hits / max(alarm.sum(), 1),
            "recall": hits / storm.sum(),
            "TSS": hits / storm.sum() - false_alarms / (~storm).sum(),
            # Average precision looks at all limits together.
            # A random forecast gets about the storm share.
            "avg_precision": average_precision_score(storm, valid[column]),
            "storm_share": storm.mean(),
        })

results = pd.DataFrame(rows).round(3)
print(f"Forecasts made in quiet times, 2015-2019: {len(valid)}\n")
print(results.to_string(index=False))
results.to_csv("report/tables/new_storms_validation.csv", index=False)
