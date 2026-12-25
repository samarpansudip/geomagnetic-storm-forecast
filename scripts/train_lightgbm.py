"""Train LightGBM for each forecast time and score it on 2015-2019."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HORIZONS = [3, 6, 12, 24]
SETTINGS = {
    "n_estimators": 2000,      # the most trees allowed; early stopping uses fewer
    "learning_rate": 0.03,     # each tree makes only a small correction
    "num_leaves": 31,          # how detailed one tree can be
    "min_child_samples": 100,  # every leaf needs 100 examples, against memorising
    "random_state": 42,
    "verbose": -1,
}

features = pd.read_csv("data/processed/features.csv", index_col="time", parse_dates=True)
table = pd.read_csv("data/processed/forecast_table.csv", index_col="time", parse_dates=True)

# Remove the test years at once, so nothing below can use them
features = features[table["split"] != "test"]
table = table[table["split"] != "test"]

# Trees and alarm limits are chosen on 2012-2014, inside the training years.
# The last day of 2011 is dropped, because its targets fall in 2012.
fit = table.index < "2011-12-31"
tune = (table.index >= "2012-01-01") & (table["split"] == "train")
valid = table["split"] == "validation"


def storm_scores(true_storm, alarm):
    """Precision, recall, F1 and TSS of a yes/no storm forecast."""
    hits = (alarm & true_storm).sum()
    misses = (~alarm & true_storm).sum()
    false_alarms = (alarm & ~true_storm).sum()
    quiet = (~alarm & ~true_storm).sum()
    recall = hits / (hits + misses)
    return {
        "alarms": hits + false_alarms,
        "precision": hits / max(hits + false_alarms, 1),
        "recall": recall,
        "F1": 2 * hits / (2 * hits + misses + false_alarms),
        "TSS": recall - false_alarms / (false_alarms + quiet),
    }


def best_limit(true_storm, probability, name):
    """Try many alarm limits and keep the one with the best score."""
    limits = np.arange(0.01, 0.91, 0.01)
    scores = [storm_scores(true_storm, probability >= x)[name] for x in limits]
    return limits[int(np.argmax(scores))]


kp_rows, storm_rows, limit_rows = [], [], []
chances = table.loc[tune | valid, ["split", "kp_known"]].copy()
for h in HORIZONS:
    # Keep only the 27-day input that belongs to this forecast time.
    # F10.7 helps the Kp model but not the storm model (compare_f107.py).
    other = [f"kp_27d_before_{x}h" for x in HORIZONS if x != h]
    X_kp = features.drop(columns=other)
    X_storm = X_kp.drop(columns="f107_yesterday")
    kp = table[f"kp_in_{h}h"]
    storm = table[f"storm_in_{h}h"]

    # Model 1: how large will Kp be?
    model = lgb.LGBMRegressor(**SETTINGS)
    model.fit(X_kp[fit], kp[fit], eval_X=X_kp[tune], eval_y=kp[tune],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    model.booster_.save_model(f"models/kp_{h}h.txt")
    forecasts = {
        "persistence": table.loc[valid, "kp_known"],
        "LightGBM": model.predict(X_kp[valid]),
    }
    for name, forecast in forecasts.items():
        error = forecast - kp[valid]
        kp_rows.append({"hours_ahead": h, "model": name,
                        "MAE": error.abs().mean(), "RMSE": (error**2).mean() ** 0.5})

    # Model 2: how likely is a storm?
    model = lgb.LGBMClassifier(**SETTINGS)
    model.fit(X_storm[fit], storm[fit], eval_X=X_storm[tune], eval_y=storm[tune],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    model.booster_.save_model(f"models/storm_{h}h.txt")
    chance_tune = model.predict_proba(X_storm[tune])[:, 1]
    chance_valid = model.predict_proba(X_storm[valid])[:, 1]

    # Save the storm chances, so other scripts can score them in new ways
    chances.loc[tune, f"chance_{h}h"] = chance_tune
    chances.loc[valid, f"chance_{h}h"] = chance_valid
    chances[f"storm_{h}h"] = storm[tune | valid]

    persistence = table.loc[valid, "kp_known"] >= 4.5
    storm_rows.append({"hours_ahead": h, "model": "persistence", "limit": np.nan,
                       **storm_scores(storm[valid], persistence)})
    for name in ["TSS", "F1"]:
        limit = best_limit(storm[tune], chance_tune, name)
        limit_rows.append({"hours_ahead": h, "name": name, "limit": limit})
        storm_rows.append({"hours_ahead": h, "model": f"LightGBM (best {name})", "limit": limit,
                           **storm_scores(storm[valid], chance_valid >= limit)})

kp_results = pd.DataFrame(kp_rows).round(3)
storm_results = pd.DataFrame(storm_rows).round(3)
print("Kp value, validation 2015-2019:")
print(kp_results.to_string(index=False))
print("\nStorm yes/no, validation 2015-2019:")
print(storm_results.to_string(index=False))

Path("report/tables").mkdir(parents=True, exist_ok=True)
kp_results.to_csv("report/tables/lightgbm_kp_validation.csv", index=False)
storm_results.to_csv("report/tables/lightgbm_storm_validation.csv", index=False)
chances.to_csv("data/processed/storm_chances.csv")
pd.DataFrame(limit_rows).to_csv("report/tables/alarm_limits.csv", index=False)
