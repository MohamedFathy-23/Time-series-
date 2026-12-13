# Airline Time Series Analysis – STAT 510 (Lessons 1–5)

Monthly international airline passengers (BITRE data, Australia), analysed with the methods of STAT 510, Lessons 1–5:
time series plots, ACF/PACF, differencing, moving average and lowess smoothing, additive/multiplicative decomposition,
seasonal ARIMA forecasting with prediction intervals, and single exponential smoothing.

The project now contains the **original single-period analysis** and an **extension with four independent scenarios**.

## Files

| File | Status | Purpose |
|---|---|---|
| `Airline_TimeSeries_STAT510.ipynb` | original, **unchanged** | Scenario 1 only (January 2009 – December 2019), the reference implementation |
| `Airline_TimeSeries_Four_Scenarios.ipynb` | **new** | Four scenarios + comparison + final conclusion + quality control (Sections 1–9) |
| `airline_scenarios.py` | **new** | Reusable functions: `load_airline_data`, `run_scenario`, `cmp_*`, `final_conclusion`, `run_quality_checks` |
| `International_airline_activity_Data.csv` | original | Data (January 2009 – July 2026) |
| `requirements.txt` | modified | Python libraries (added `scipy`, `python-pptx`, `pillow`) |
| `build_deck.py` | **new** | Builds the updated presentation from `tables/` and `figures/` (see "PowerPoint" below) |
| `Time Series Analysis - Four Scenarios.pptx` | **new** | Updated presentation, 11 slides: Scenario 1 (slides 1-4) + Scenarios 2-4 and the comparison (slides 5-11) |
| `README.md` | modified | This file |
| `Time Series Analysis of International Airline Passenger Traffic.pptx` | original, unchanged | Original 4-slide presentation (Scenario 1); it is the starting point of `build_deck.py` |

Running the new notebook also creates two folders: `figures/` (every plot as PNG) and `tables/` (every comparison table as CSV).

## The four scenarios

| Scenario | Period | Observations | Purpose |
|---|---|---|---|
| 1 | Jan 2009 – Dec 2019 | 132 | Pre-COVID (the original analysis) |
| 2 | Jan 2020 – Dec 2022 | 36 | COVID-19 impact |
| 3 | Jan 2023 – Jul 2026 | 43 | Post-COVID recovery |
| 4 | Jan 2009 – Jul 2026 | 211 | Complete period |

The last month in the file is July 2026; no values are created for later months. 2026 is a partial year (7 months).

Each scenario is analysed **independently** by `run_scenario(full_series, start_date, end_date, scenario_name)`:
its own filtered series, statistics, smoothers, decompositions, four SARIMA candidates, AIC/BIC/MSE selection,
residual diagnostics, Ljung-Box test (lags 12 and 24), 12-month forecast with 95% prediction intervals,
exponential smoothing with its own alpha, and forecast comparison. No fitted result is reused between scenarios.

## How to run

1. **Install Python 3.9 or newer**, then the libraries:
   ```
   pip install -r requirements.txt
   ```
2. **Keep the CSV in the same folder as the notebooks** (name: `International_airline_activity_Data.csv`).
   Another name can be set with `DATA_FILE` in `airline_scenarios.py`.
3. **Start Jupyter** from that folder:
   ```
   jupyter notebook
   ```
4. Open `Airline_TimeSeries_Four_Scenarios.ipynb` and choose **Kernel → Restart & Run All**.
   (`airline_scenarios.py` must stay next to the notebook.)

Run without opening Jupyter:
```
jupyter nbconvert --to notebook --execute --inplace Airline_TimeSeries_Four_Scenarios.ipynb
```

The original notebook is run in the same way (`Airline_TimeSeries_STAT510.ipynb`).

## PowerPoint

`Time Series Analysis - Four Scenarios.pptx` keeps the four original slides (Scenario 1, with the page counter and kickers updated) and adds:

| Slide | Content |
|---|---|
| 5 | The four periods, the method and the data limits |
| 6-8 | Scenario 2, 3 and 4: series, forecast with 95% interval, trend / seasonality / stationarity / model cards |
| 9 | Traffic level per year, summary statistics and recovery against 2019 |
| 10 | Model comparison (selected SARIMA, AIC, one-step error, exponential smoothing, Ljung-Box, forecast) |
| 11 | Conclusion |

All numbers on slides 5-11 are read from `tables/*.csv` and all plots from `figures/*.png`. To rebuild the presentation from **your own run** of the notebook:

```
jupyter nbconvert --to notebook --execute --inplace Airline_TimeSeries_Four_Scenarios.ipynb
python build_deck.py
```

`build_deck.py` always starts from the original 4-slide file and writes `Time Series Analysis - Four Scenarios.pptx` (options: `--src`, `--out`, `--tables`, `--figures`).

## Settings (top of `airline_scenarios.py`)

| Setting | Default | Meaning |
|---|---|---|
| `DATA_FILE` | `International_airline_activity_Data.csv` | CSV file name |
| `S` | `12` | Seasonal span |
| `H` | `12` | Months to forecast |
| `MAX_LAGS` | `36` | ACF/PACF lags (reduced automatically to n/2 − 1 for short series) |
| `SCENARIO_DEFS` | four periods | Names, start and end months |
| `CANDIDATES` | four structures | (0,1,1)×(0,1,1)12, (1,1,0)×(0,1,1)12, (1,1,1)×(0,1,1)12, (0,1,1)×(1,1,0)12 |

`run_scenario(..., decomp_type="additive" | "multiplicative")` can override the automatic decomposition choice.

## Methodological notes

- **Same aggregation everywhere:** Total passengers = Passengers In + Passengers Out, summed over all airlines and countries; `..` is a missing value that is not counted.
- **Short series (Scenarios 2 and 3):** the number of ACF/PACF lags is reduced to n/2 − 1 when needed; the Ljung-Box test is computed only at lags smaller than the number of residuals (with 23 residuals in Scenario 2, lag 24 cannot be tested and is reported as not computable, not forced).
- **Decomposition type:** chosen by the Lesson 5.1 rule, made objective: multiplicative if the yearly seasonal swing is more stable as a share of the yearly mean than in passengers (complete years only); multiplicative is skipped automatically if the series has zero or negative values.
- **Warnings are not suppressed** (the original notebook silenced them). SARIMA convergence is reported in the model tables.
- **Actual vs forecast:** actual months that exist after a scenario are drawn as a dashed line labelled *not used for fitting*; they are never used to estimate any model.
- AIC, BIC and MSE are compared *within* a scenario only; across scenarios the notebook uses RMSE as a percentage of the mean level.

## Expected columns

`Month`, `Scheduled Operator`, `Country to/from`, `Passengers In`, `Passengers Out`.

## Common problems

- **`FileNotFoundError`**: the CSV is not in the notebook folder.
- **`ModuleNotFoundError: airline_scenarios`**: start Jupyter from the project folder so that `airline_scenarios.py` is found.
- **`ModuleNotFoundError: statsmodels`** (or other): run `pip install -r requirements.txt` in the same Python environment that Jupyter uses.
- **Convergence warnings from SARIMAX**: they are shown on purpose; check the `Converged` column of the model table in the affected scenario.
