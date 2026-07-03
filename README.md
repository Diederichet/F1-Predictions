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
python -m pip install --upgrade pip
pip install -e .
```

FastF1 downloads timing and result data on first use. The local cache is stored
under `data/cache/fastf1`.

Tkinter is used for the optional desktop GUI. It is included with most standard
Windows Python installs, so there is usually nothing extra to install for the
GUI itself.

## GUI

```powershell
python -m f1_p10_predictor gui
```

The GUI has separate tabs for race predictions and temporal backtests. It
streams fetch/training output into the window while the job runs and exposes the
main tuning parameters:

- `Regularization C`: higher values let the logistic model fit more tightly.
- `Balance P10 class`: weights the rare P10 rows more heavily.
- `Holdout fraction`: controls how much recent history is reserved for the
  backtest.
- `Before qualifying`: predicts from inferred entrants when qualifying data is
  not available yet.

## Predict a Race

Run this after qualifying when possible:

```powershell
python -m f1_p10_predictor predict --season 2026 --round 11 --start-season 2018 --top 10
```

Model tuning flags are also available from the command line:

```powershell
python -m f1_p10_predictor predict --season 2026 --round 11 --regularization-c 0.5 --no-class-balance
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

You can tune the holdout split and model regularization:

```powershell
python -m f1_p10_predictor backtest --start-season 2018 --end-season 2025 --holdout-fraction 0.25 --regularization-c 0.5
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
