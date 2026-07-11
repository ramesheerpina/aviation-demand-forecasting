# Forecasting US Air-Travel Demand (TSA Passenger Volumes)

An end-to-end time-series forecasting project on a dataset I care about personally
(I love airplanes): **how many people pass through US airport security each month,
and can we forecast it?** Along the way it puts a modern forecasting tool
(Prophet) head-to-head against a classical statistical model (SARIMA) and a
deliberately dumb baseline.

---

## TL;DR - What I Found

| Finding | Result |
| --- | --- |
| **The winner** | A trivial **seasonal-naive baseline ("same month last year") beat every model**, at **1.09% WMAPE**. Complexity has to earn its keep. |
| **Domain knowledge > tuning** | Dropping the pandemic years from Prophet's training cut its error **3x** (4.43% -> 1.50%) - one judgment call beat any hyperparameter search. |
| **Models have different appetites** | Prophet did *better* on less, cleaner data. SARIMA *needed* the long history just to function (it silently broke on only 3 seasonal cycles). There is no single "best model." |

The headline isn't "I built a great model." It's that I built several reasonable
models, benchmarked them honestly against a trivial baseline, **the baseline
won**, and I can explain exactly *why* - which is the result that should actually
change how you proceed.

---

## The Data

- **Source:** [TSA checkpoint passenger volumes](https://www.tsa.gov/travel/passenger-volumes) - public US government data, one page per year (2019-2026).
- **Ingestion:** TSA offers no bulk download, so I **scraped** it: each year's
  page is an HTML `<table>`, parsed with `pandas.read_html`, then stitched into
  one continuous series.
- **Granularity:** Daily (~2,740 rows), aggregated to **monthly** (90 points,
  Jan 2019 - Jun 2026) for modeling.
- **The narrative arc:** the series contains the **2020 pandemic collapse**
  (daily volume cratered from ~2.2M to ~200K, a ~90% drop) and the multi-year
  recovery back above 2019 levels - a real *structural break*, which is what
  makes forecasting it interesting.

### Data-wrangling gotchas handled
- **Reversed current-year page:** the in-progress year lists newest-first while
  every other year runs Jan->Dec. Caught it and sorted chronologically before
  modeling (a jumbled time series produces garbage forecasts).
- **Incomplete final month:** the last month was a 2-day stub (~5.5M vs a normal
  ~80M), a false cliff. Dropped it with a self-documenting date filter.
- **Format consistency check:** verified all 8 yearly pages shared the same
  schema *before* trusting the loop, rather than assuming it.

---

## Method

1. **Scrape + assemble** - loop over 8 saved TSA pages, `pd.read_html`, concat.
2. **Clean** - parse dates, sort chronologically, sanity-check dtypes / missing
   values / duplicates / date range.
3. **EDA** - plotted daily (revealed both **weekly** *and* **yearly**
   seasonality) then monthly (smoother trend + clean yearly cycle + the crater).
4. **Aggregate to monthly** - a deliberate choice: daily data's double
   seasonality (weekly + yearly) is exactly where classical SARIMA breaks down,
   so monthly gives a *fair* fight between a classical and a modern model.
5. **Backtest** - time-based split (train Jan 2019 - Jun 2025; test the most
   recent 12 months). No shuffling: shuffling a time series leaks the future.
6. **Models:**
   - **Seasonal-naive baseline** - "this month = same month one year ago."
   - **Prophet (full history)** - additive `trend + seasonality`.
   - **Prophet (recent-only, 2022-07+)** - same model, pandemic years removed.
   - **SARIMA (full history)** - classical `(1,1,1)(1,1,1)[12]`.
7. **Evaluate** - **WMAPE** (weighted MAPE), robust to the scale of the series.

---

## Results

| Rank | Model | WMAPE (lower is better) |
| --- | --- | --- |
| **1** | **Seasonal-naive baseline** | **1.09%** |
| 2 | Prophet (recent-only) | 1.50% |
| 3 | SARIMA (full history) | 3.38% |
| 4 | Prophet (full history) | 4.43% |

![Forecast vs actual](forecast_comparison.png)

**Why the baseline won:** travel has plateaued into steady, modest growth, so the
most recent year is an excellent proxy for the next one. The naive method only
ever looks back 12 months, so it automatically uses the current "new normal" and
ignores the messy pandemic history entirely. The models, trained across two very
different regimes (pre- and post-COVID), had their estimates contaminated by that
structural break.

**Why recent-only Prophet nearly caught it:** removing the 2020-2021 chaos let
Prophet focus on the current regime - the same logic the baseline uses for free.

**Why SARIMA needed all the data:** on only 3 seasonal cycles it emitted a
`Too few observations to estimate seasonal ARMA` warning and *silently zeroed its
seasonal terms*. Reading that warning (rather than trusting the number) mattered:
SARIMA is data-hungry for seasonality and only became trustworthy on the full
history.

**What I'd do next:** add COVID as an explicit event/regressor so Prophet can
model the shock instead of averaging through it; try `auto_arima` to search SARIMA
orders; and forecast at *daily* granularity with Prophet to exploit the weekly
seasonality that monthly aggregation throws away.

---

## Concepts Demonstrated

- **Web scraping** public data: fetch (HTTP, User-Agent, corporate-proxy /
  DNS debugging) vs. parse (`pd.read_html` on HTML tables).
- **Time-series fundamentals:** trend, weekly *vs* yearly seasonality, and how
  data **granularity** determines which seasonal patterns are even visible.
- **Resampling** (daily -> monthly) as the time-series analogue of `groupby`.
- **Stationarity & differencing** - and why SARIMA requires them.
- **Backtesting / out-of-time validation** and why you never shuffle a time
  series (data leakage).
- **WMAPE** and why metric choice matters.
- **Always benchmark against a naive baseline** - complexity must justify itself.
- **Model selection judgment:** classical (SARIMA) vs modern (Prophet), their
  differing data appetites, and how a domain-knowledge training-window choice can
  beat any amount of tuning.
- **Reading model warnings** as diagnostic signal, not noise.

---

## Tech Stack

`Python` * `pandas` * `Prophet` * `statsmodels (SARIMAX)` * `matplotlib` *
`Jupyter` * `uv`

## Run It Yourself

```bash
uv venv
uv pip install pandas prophet statsmodels matplotlib jupyterlab lxml html5lib
.venv/bin/jupyter lab   # open tsa_forecasting.ipynb
```

The saved TSA pages live in `passenger_volume/`, so the notebook is fully
reproducible offline (Kernel > Restart Kernel and Run All Cells).

---

*A small project with a big lesson: let the data overrule your gut, always beat
the dumbest reasonable baseline, and remember that more history isn't always
better - history from a different regime can actively hurt you.*
