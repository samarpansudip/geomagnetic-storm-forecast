"""Score the finished models. Rehearse on 2015-2019, then use 2020-2025 only once.

    uv run python scripts/final_test.py validation
    uv run python scripts/final_test.py test
"""

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HORIZONS = [3, 6, 12, 24]
STORM_LIMIT = 4.5
REPEATS = 500

if len(sys.argv) != 2 or sys.argv[1] not in ("validation", "test"):
    sys.exit("Write 'validation' or 'test' after the script name.")
split = sys.argv[1]

features = pd.read_csv("data/processed/features.csv", index_col="time", parse_dates=True)
table = pd.read_csv("data/processed/forecast_table.csv", index_col="time", parse_dates=True)
limits = pd.read_csv("report/tables/alarm_limits.csv").set_index(["hours_ahead", "name"])["limit"]

train = table[table["split"] == "train"]
features = features[table["split"] == split]
table = table[table["split"] == split]
quiet_now = table["kp_known"] < STORM_LIMIT

# Whole months are drawn again and again, to see how much luck is in a score
month_number = (table.index.year - table.index.year.min()) * 12 + table.index.month - 1
rows_of_month = [np.flatnonzero(month_number == m) for m in range(month_number.max() + 1)]
months = len(rows_of_month)
rng = np.random.default_rng(42)
draws = [np.concatenate([rows_of_month[m] for m in rng.integers(0, months, months)])
         for _ in range(REPEATS)]


def luck_range(score):
    """95% range of a score over the random draws of months."""
    low, high = np.percentile([score(rows) for rows in draws], [2.5, 97.5])
    return f"{low:.3f} to {high:.3f}"


def storm_scores(storm, alarm):
    """Yes/no scores of a storm forecast."""
    hits = (alarm & storm).sum()
    false_alarms = (alarm & ~storm).sum()
    recall = hits / storm.sum()
    return {"storms": storm.sum(), "alarms": alarm.sum(),
            "precision": hits / max(alarm.sum(), 1), "recall": recall,
            "F1": 2 * hits / (alarm.sum() + storm.sum()),
            "TSS": recall - false_alarms / (~storm).sum()}


kp_rows, storm_rows, chance_rows, year_rows = [], [], [], []
for h in HORIZONS:
    kp = table[f"kp_in_{h}h"].to_numpy()
    storm = kp >= STORM_LIMIT
    known = table["kp_known"].to_numpy()

    # Kp value: two baselines and LightGBM
    train_month = (train.index + pd.Timedelta(hours=h)).month
    this_month = (table.index + pd.Timedelta(hours=h)).month
    monthly_mean = train[f"kp_in_{h}h"].groupby(train_month).mean()
    kp_model = lgb.Booster(model_file=f"models/kp_{h}h.txt")
    kp_forecast = {
        "persistence": known,
        "climatology": monthly_mean.loc[this_month].to_numpy(),
        "LightGBM": kp_model.predict(features[kp_model.feature_name()]),
    }
    for name, forecast in kp_forecast.items():
        error = np.abs(forecast - kp)
        kp_rows.append({"hours_ahead": h, "model": name, "MAE": error.mean(),
                        "MAE_range": luck_range(lambda rows: error[rows].mean()),
                        "RMSE": (error**2).mean() ** 0.5})

    # Storm yes/no, with the alarm limits chosen on 2012-2014
    storm_model = lgb.Booster(model_file=f"models/storm_{h}h.txt")
    chance = storm_model.predict(features[storm_model.feature_name()])
    alarms = {"persistence": known >= STORM_LIMIT}
    for name in ["F1", "TSS"]:
        alarms[f"LightGBM (best {name})"] = chance >= limits[(h, name)]
    for name, alarm in alarms.items():
        storm_rows.append({"hours_ahead": h, "model": name, **storm_scores(storm, alarm)})

    # All alarm limits together, for all forecasts and for quiet conditions only
    for group, keep in [("all", np.full(len(table), True)), ("quiet now", quiet_now.to_numpy())]:
        for name, value in [("last Kp", known), ("LightGBM", chance)]:
            chance_rows.append({
                "hours_ahead": h, "forecasts": group, "model": name,
                "avg_precision": average_precision_score(storm[keep], value[keep]),
                "range": luck_range(lambda rows: average_precision_score(
                    storm[rows][keep[rows]], value[rows][keep[rows]])),
                "storm_share": storm[keep].mean()})

    # Every year on its own
    for year in sorted(set(table.index.year)):
        rows = table.index.year == year
        year_rows.append({"hours_ahead": h, "year": year, "storms": storm[rows].sum(),
                          "MAE_persistence": np.abs(known - kp)[rows].mean(),
                          "MAE_LightGBM": np.abs(kp_forecast["LightGBM"] - kp)[rows].mean(),
                          "AP_last_Kp": average_precision_score(storm[rows], known[rows]),
                          "AP_LightGBM": average_precision_score(storm[rows], chance[rows])})

print(f"Split: {split}, {table.index.min()} to {table.index.max()}, {len(table)} forecasts")
results = {"kp": kp_rows, "storm": storm_rows, "chance": chance_rows, "years": year_rows}
for name, rows in results.items():
    result = pd.DataFrame(rows).round(3)
    print(f"\n{name}:")
    print(result.to_string(index=False))
    result.to_csv(f"report/tables/final_{name}_{split}.csv", index=False)
