# Member 2 restored files

This folder preserves Member 2's original work from commit `9b9e7ce` without overwriting current team outputs.

## Notebook restoration

`team_analysis.ipynb` now contains two extra cells right after section `3.2 Logistic Regression`:

- `3.2b Restored Member 2 Logistic Regression baseline and sensitivity analysis`
- The restored code: `logit_pipe`, `cost_at`, `logit_metrics`, `C` sweep, threshold sweep, and `results.json` validation update.

The restored cell uses the current shared `make_preprocessor(scale_numeric=True)` (which includes `SimpleImputer`) so it remains runnable with the current `clean_data`, which no longer imputes missing values before modeling. The exact original code from `9b9e7ce` is saved in:

- `member2_logistic_baseline_original_9b9e7ce.py`

The runnable adapted version is saved in:

- `member2_logistic_baseline.py`

## Original Member 2 snapshot (commit 9b9e7ce)

`original_9b9e7ce/` contains the versions of Member 2's files from commit `9b9e7ce`:

- `build_history.py`
- `customer_history.csv`
- `dashboard_summary.json` (original path: `dashboard/summary.json`)
- `decisions.csv`
- `policy.py`
- `results.json`
- `segments.csv`

These are archive copies only. The current root files are kept untouched because later teammates refit the HGB pipeline and regenerated outputs; overwriting them would make `results.json`, `decisions.csv`, `dashboard/summary.json`, and `holdout_predictions.csv` inconsistent.
