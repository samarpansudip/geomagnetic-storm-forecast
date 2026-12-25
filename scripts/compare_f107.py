"""Does F10.7 really help? Train each model with and without it."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

HORIZONS = [3, 6, 12, 24]
REPEATS = 500
# The same settings as in train_lightgbm.py
SETTINGS = {"n_estimators": 2000, "learning_rate": 0.03, "num_leaves": 31,
            "min_child_samples": 100, "random_state": 42, "verbose": -1}

features = pd.read_csv("data/processed/features.csv", index_col="time", parse_dates=True)
table = pd.read_csv("data/processed/forecast_table.csv", index_col="time", parse_dates=True)
features = features[table["split"] != "test"]
table = table[table["split"] != "test"]

fit = table.index < "2011-12-31"
tune = (table.index >= "2012-01-01") & (table["split"] == "train")
valid = table["split"] == "validation"

# Number the 60 validation months, so we can resample whole months
times = table.index[valid]
month_number = (times.year - 2015) * 12 + times.month - 1
rows_of_month = [np.flatnonzero(month_number == m) for m in range(60)]
rng = np.random.default_rng(42)

rows, kp_rows = [], []
for h in HORIZONS:
    storm = table[f"storm_in_{h}h"]
    truth = storm[valid].to_numpy()
    kp = table[f"kp_in_{h}h"]
    other = [f"kp_27d_before_{x}h" for x in HORIZONS if x != h]

    chance, kp_error = {}, {}
    for name, drop in [("with", other), ("without", other + ["f107_yesterday"])]:
        X = features.drop(columns=drop)
        model = lgb.LGBMClassifier(**SETTINGS)
        model.fit(X[fit], storm[fit], eval_X=X[tune], eval_y=storm[tune],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        chance[name] = model.predict_proba(X[valid])[:, 1]

        # The same test for the model that forecasts the Kp value
        model = lgb.LGBMRegressor(**SETTINGS)
        model.fit(X[fit], kp[fit], eval_X=X[tune], eval_y=kp[tune],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        kp_error[name] = np.abs(model.predict(X[valid]) - kp[valid].to_numpy())

    # Draw 60 random months again and again. If the difference changes sign
    # often, it may be only luck.
    differences, kp_differences = [], []
    for _ in range(REPEATS):
        pick = np.concatenate([rows_of_month[m] for m in rng.integers(0, 60, 60)])
        differences.append(average_precision_score(truth[pick], chance["without"][pick])
                           - average_precision_score(truth[pick], chance["with"][pick]))
        kp_differences.append(kp_error["without"][pick].mean() - kp_error["with"][pick].mean())
    low, high = np.percentile(differences, [2.5, 97.5])

    rows.append({
        "hours_ahead": h,
        "AP_with": average_precision_score(truth, chance["with"]),
        "AP_without": average_precision_score(truth, chance["without"]),
        "diff_low": low,
        "diff_high": high,
        "brier_with": brier_score_loss(truth, chance["with"]),
        "brier_without": brier_score_loss(truth, chance["without"]),
        "mean_chance_with": chance["with"].mean(),
        "mean_chance_without": chance["without"].mean(),
        "real_storm_share": truth.mean(),
    })

    low, high = np.percentile(kp_differences, [2.5, 97.5])
    kp_rows.append({
        "hours_ahead": h,
        "MAE_with": kp_error["with"].mean(),
        "MAE_without": kp_error["without"].mean(),
        "diff_low": low,
        "diff_high": high,
    })

results = pd.DataFrame(rows).round(4)
print("Storm models with and without F10.7, validation 2015-2019:")
print(results.to_string(index=False))
results.to_csv("report/tables/f107_comparison_validation.csv", index=False)

kp_results = pd.DataFrame(kp_rows).round(4)
print("\nKp models with and without F10.7, validation 2015-2019:")
print(kp_results.to_string(index=False))
kp_results.to_csv("report/tables/f107_comparison_kp_validation.csv", index=False)
