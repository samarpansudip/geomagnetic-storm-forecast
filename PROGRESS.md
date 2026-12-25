# PROGRESS - Geomagnetic Storm Forecasting

## About me
- MSc Data Science and Analytics student, EPITA Paris
- BSc Physics, Mathematics and Statistics, Tribhuvan University, Nepal
- BSc final-year project: solar wind parameters and electron flux during geomagnetic storms (OMNI and GOES data)
- Research Member, Pokhara Astronomical Society
- Project 1 done: France electricity forecasting (LightGBM, Airflow, FastAPI, Docker, Grafana)
- Windows, VS Code, uv, Git | GitHub: samarpansudip

## Project
Predict geomagnetic storms (Kp index, 3 to 24 hours ahead) from NASA OMNI hourly solar wind data, 1998-2025. Research-style project ending with a short LaTeX report.

## Phase checklist
- [ ] 1 Setup and data download
- [ ] 2 Exploration (storms, solar cycle, physics)
- [ ] 3 Baselines (persistence, climatology)
- [ ] 4 Models (LightGBM regression and storm classification)
- [ ] 5 Rare-event evaluation and explanation
- [ ] 6 LaTeX report and final README

## Session log
### 2026-12-25
- Did: received the starter project
- Learned:
- Next: uv setup, run scripts/download_omni.py, first commit and push

## Session 1: data and exploration

- Density is missing mostly during ..., so I should not ...
- When Bz is southward and the wind is faster, ...
- The year with most storm hours was ..., not ..., because ...
- One thing that surprised me: ...

- Did: data check, storm plots, forecast table, baselines, LightGBM, SHAP, F10.7 test, final test on 2020-2025
- Learned: accuracy misleads for rare storms; show precision beside TSS; a much-used input is not always useful
- Result: Kp error 17-20% below persistence; storm warnings useful at 3-6 h, weak at 24 h
- Next: plot the May 2024 storm forecast, then the LaTeX report