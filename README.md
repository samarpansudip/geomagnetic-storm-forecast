# Geomagnetic Storm Forecasting with Machine Learning

Predicting geomagnetic storms on Earth from solar wind measurements, using NASA OMNI data and machine learning.

> Work in progress. This README grows as each phase is finished.

## Why this project

When a fast stream of solar wind or a coronal mass ejection hits the Earth's magnetic field, it can cause a geomagnetic storm. Strong storms can damage satellites, disturb GPS and radio communication, and overload power grids. Storm strength is measured with the **Kp index** (0 to 9; a storm is Kp 5 or more) and the **Dst index** (strongly negative during storms).

This project continues my BSc Physics final-year project (Tribhuvan University, 2021), where I analysed how solar wind parameters and electron flux change during geomagnetic storms. Here I try to **predict** storms a few hours ahead with machine learning.

## Data

- **NASA OMNI 2 hourly data** from the [Space Physics Data Facility](https://omniweb.gsfc.nasa.gov/): solar wind speed, density, temperature, pressure, magnetic field (B, By, Bz in GSM coordinates) and the Kp, Dst and AE geomagnetic indices, 1998-2025.

## Plan

| Phase | What | Status |
|---|---|---|
| 1 | Setup and data download | in progress |
| 2 | Exploration: storms, solar cycle, solar wind vs Kp (the physics) | |
| 3 | Baselines: persistence and climatology | |
| 4 | Models: LightGBM for Kp 3 to 24 hours ahead, and storm / no storm | |
| 5 | Rare-event evaluation (precision, recall, TSS) and explanation (SHAP, physics check) | |
| 6 | Short research report in LaTeX, final results | |

## How to run

```bash
uv sync
uv run python scripts/download_omni.py
```

## Author

Sudip Kumar Paudel, MSc Data Science and Analytics, EPITA Paris
[GitHub](https://github.com/samarpansudip) | [LinkedIn](https://www.linkedin.com/in/sudipkumarpaudel/)
