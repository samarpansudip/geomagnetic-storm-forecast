# Geomagnetic Storm Forecasting with Machine Learning

Predicting geomagnetic storms on Earth from solar wind measurements, using NASA OMNI data and machine learning.

> Finished in December 2026: data, models, final test on 2020-2025 and a short report.

## Why this project

When a fast stream of solar wind or a coronal mass ejection hits the Earth's magnetic field, it can cause a geomagnetic storm. Strong storms can damage satellites, disturb GPS and radio communication, and overload power grids. Storm strength is measured with the **Kp index** (0 to 9; a storm is Kp 5- or more) and the **Dst index** (strongly negative during storms).

This project continues my BSc Physics final-year project (Tribhuvan University, 2021), where I analysed how solar wind parameters and electron flux change during geomagnetic storms. Here I try to **predict** storms a few hours ahead with machine learning.

## Data

- **NASA OMNI 2 hourly data** from the [Space Physics Data Facility](https://omniweb.gsfc.nasa.gov/): solar wind speed, density, temperature, pressure, magnetic field (B, By, Bz in GSM coordinates) and the Kp, Dst and AE geomagnetic indices, 1998-2025.

## Plan

| Phase | What | Status |
|---|---|---|
| 1 | Setup and data download | done |
| 2 | Exploration: storms, solar cycle, solar wind vs Kp (the physics) | done |
| 3 | Baselines: persistence and climatology | done |
| 4 | Models: LightGBM for Kp 3 to 24 hours ahead, and storm / no storm | done |
| 5 | Rare-event evaluation (precision, recall, TSS) and explanation (SHAP, physics check) | done |
| 6 | Short research report in LaTeX, final results | done |

## Results

Mean absolute error of Kp on the test years 2020-2025 (lower is better):

| Hours ahead | Persistence | Climatology | LightGBM |
|---|---|---|---|
| 3 | 0.830 | 1.043 | **0.690** |
| 6 | 0.923 | 1.043 | **0.765** |
| 12 | 1.035 | 1.043 | **0.848** |
| 24 | 1.157 | 1.043 | **0.931** |

- **Storms:** average precision 3 hours ahead is 0.444, against 0.338 when only the last Kp is used.
- **Limits:** the storm warnings are weak from quiet conditions and not useful 24 hours ahead. The models gave no alarm before the May 2024 storm began.

The models were trained on 1998-2014 and checked on 2015-2019. The test years were scored once, with frozen models.

The full report: [PDF](report/report.pdf), [LaTeX source](report/report.tex)
![Share of storm hours by Bz and wind speed](report/figures/bz_speed_kp.png)

*Training years: storms are most common when Bz points south (negative) and the wind is fast.*

![Forecasts during the May 2024 storm](report/figures/storm_2024.png)

*May 2024: the models saw the storm only after it had started, and forecast the peak too low.*

## How to run

```bash
uv sync
uv run python scripts/download_omni.py
uv run python scripts/make_targets.py
uv run python scripts/baselines.py
uv run python scripts/make_features.py
uv run python scripts/check_leakage.py
uv run python scripts/train_lightgbm.py
uv run python scripts/score_new_storms.py
uv run python scripts/explain_model.py
uv run python scripts/compare_f107.py
uv run python scripts/final_test.py validation
```

The final test (`final_test.py test`) was run only once, with frozen models. Do not use its scores to improve the models.

## Author

Sudip Kumar Paudel, MSc Data Science and Analytics, EPITA Paris
[GitHub](https://github.com/samarpansudip) | [LinkedIn](https://www.linkedin.com/in/sudipkumarpaudel/)
