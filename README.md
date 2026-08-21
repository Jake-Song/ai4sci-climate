# Forecasting El Nino Three Months Ahead

This beginner project uses machine learning to forecast the monthly Nino 3.4
sea-surface-temperature anomaly three months ahead. It is designed to teach
climate anomalies, time-series validation, physical baselines, and cautious
interpretation—not to produce an operational ENSO forecast.

The observations come from the
[NOAA Physical Sciences Laboratory](https://psl.noaa.gov/data/timeseries/month/Nino34/).
NOAA defines Nino 3.4 as the average SST anomaly over 5 N-5 S, 170 W-120 W.
The notebook downloads NOAA's CSV on first run and records its retrieval date
under `data/raw/`; that cache is ignored by Git because the source can be
revised.

## Start here

Install the environment and launch the notebook:

```bash
uv sync --group dev
uv run jupyter lab notebooks/enso_forecast.ipynb
```

Read and run the notebook from top to bottom. It explains each climate and ML
concept before using it. Everything runs on CPU.

To validate the project without opening Jupyter:

```bash
uv run pytest
uv run jupyter nbconvert \
  --to notebook \
  --execute notebooks/enso_forecast.ipynb \
  --output-dir=executed_notebooks
```

The second command needs internet access only when the NOAA file is not already
cached.

## What counts as success?

The goal is a reproducible and scientifically honest comparison among a
zero-anomaly baseline, a persistence forecast, and ridge regression. The ML
model does not have to win. Discovering that a simple baseline is difficult to
beat is a useful climate-forecasting result.

The notebook also shows informal warm/neutral/cool categories at +/-0.5 C.
These are not official El Nino or La Nina declarations. NOAA's operational
Oceanic Nino Index uses three-month running means and checks that ocean and
atmosphere behavior are coupled.

## Repository map

- `notebooks/enso_forecast.ipynb`: the main lesson and experiment.
- `src/ai4sci_climate/enso.py`: tested data, feature, split, and metric helpers.
- `tests/test_enso.py`: checks missing values, monthly cadence, alignment, and
  chronological splitting.
- `main.py`: a small pointer for people who run the original scaffold entrypoint.

## Suggested one-week pace

1. Learn ENSO and anomalies; download and visualize the data.
2. Inspect autocorrelation and define the three-month target.
3. Build lagged features and confirm their dates by hand.
4. Compare baselines and choose ridge regularization on validation data.
5. Open the test period once, diagnose errors, and write your conclusion.
6. As an optional extension, compare a random forest without changing the test
   period or the meaning of the target.

## Data citation

The Nino 3.4 index is calculated by NOAA PSL from the HadISST1.1 analysis. For
formal reuse, follow the citation guidance on the
[NOAA dataset page](https://psl.noaa.gov/data/timeseries/month/Nino34/), which
references Rayner et al. (2003), doi:10.1029/2002JD002670.
