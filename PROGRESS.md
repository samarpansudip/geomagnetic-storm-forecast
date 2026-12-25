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

- Density is missing mostly during the Halloween storms of October 2003, probably because strong particles from the Sun disturbed the instrument. I should not delete these rows, because the model would lose part of the rare extreme storms.
- When Bz points south, storms become more common as the wind gets faster. For Bz between -10 and -5 nT, storms happen in 89% of hours above 700 km/s. Since E = -V x Bz, faster wind brings in more energy.
- The year with the most storm hours was 2003, not 2001, the year of highest solar activity. The wind was much faster in 2003. After solar maximum, large coronal holes often send fast wind towards Earth, and the October 2003 eruptions added more storms.