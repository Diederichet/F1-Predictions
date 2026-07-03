# F1 P10 Predictor

This project builds a race-weekend machine learning model that ranks Formula 1
drivers by probability of finishing exactly 10th.

The model is intentionally framed as a rare-event ranking problem: every
driver/race entry becomes one training row, and the target is whether that row
finished P10. Features include current qualifying/grid information when
available, previous races from the same season, driver/team recent form, and
driver/team history at the same circuit.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

FastF1 downloads timing and result data on first use. The local cache is stored
under `data/cache/fastf1`.

## Predict a Race

Run this after qualifying when possible:

```powershell
python -m f1_p10_predictor predict --season 2026 --round 11 --start-season 2018 --top 10
```

If qualifying has not happened yet, use:

```powershell
python -m f1_p10_predictor predict --season 2026 --round 11 --start-season 2018 --before-qualifying
```

Predictions are written to `outputs/` as CSV files.

## Backtest

```powershell
python -m f1_p10_predictor backtest --start-season 2018 --end-season 2025
```

The backtest uses a temporal holdout and reports ranking-oriented metrics:

- `top_1_hit_rate`: how often the highest-ranked driver was the actual P10.
- `top_3_hit_rate`: how often the actual P10 was in the model's top three.
- `mean_reciprocal_rank`: average inverse rank of the actual P10 driver.

## Notes

- The first run can take a while because FastF1 fetches historical sessions.
- Current-season results are only available after sessions are completed and
  published by FastF1's data sources.
- This is a strong baseline, not a betting system. P10 is noisy by nature:
  safety cars, penalties, retirements, and strategy variance matter a lot.
