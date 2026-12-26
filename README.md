# Geopolitical risk and the volatility of European defence stocks

Advanced Data Analytics, HEC Lausanne, autumn 2026 · Sebastiano Mulas

**Question.** Does geopolitical risk (threats and acts) help forecast the volatility of European defence stocks beyond past volatility, and more than for the broad market?

The project forecasts next week's realized variance of six European defence stocks and the EURO STOXX 50. It compares a HAR benchmark, which uses only past volatility, with models that add the lagged Geopolitical Risk index of Caldara and Iacoviello, split into threats and acts.

## Install

```
pip install -r requirements.txt
```

## Run, in this order

All notebooks are in `code/`. Run each one top to bottom (Restart Kernel → Run All).

| Notebook | What it does | Output |
|---|---|---|
| `01_get_data.ipynb` | downloads prices (Yahoo Finance), tries the VSTOXX (not found) and downloads the daily GPR | `data/raw/` |
| `02_clean.ipynb` | cleans prices, builds returns, HAR inputs, lagged GPR variables | `data/processed/panel.csv`, `figures/fig01_data_overview.png` |
| `03_forecast.ipynb` | rolling-window HAR and HAR + GPR forecasts, main and robustness specifications | `data/processed/forecasts.csv` |
| `04_evaluate.ipynb` | QLIKE and MSE ratios, Clark-West tests, robustness and sub-period tables | `data/processed/evaluation_tables.csv`, `figures/fig02_qlike_ratio.png` |
| `05_high_risk.ipynb` | does GPR help on high-risk days (90th and 95th percentile)? | `data/processed/high_risk_tables.csv` |
| `06_neural_network.ipynb` | neural network with and without GPR; hyperparameters chosen on 2017–2019 only | `data/processed/nn_forecasts.csv`, `nn_tables.csv`, `nn_validation.csv` |
| `07_diagnostics.ipynb` | why GPR does not help: in-sample fit, coefficient stability, extrapolation, concentration of the loss (descriptive) | `figures/fig03_rolling_coefficients.png`, `figures/fig04_gain_by_distance.png`, `data/processed/diag_*.csv` |
| `08_exploratory_normalised.ipynb` | **exploratory**, added after the results: GPR normalised by its trailing 250-day level | `data/processed/exploratory_normalised*.csv` |
| `09_extensions.ipynb` | **exploratory**, specified in Part 2 before computing: E1 panel of the six defence stocks, E2 horizon of 22 days | `data/processed/ext_e1_e2_*.csv` |

**Paper.** `paper/main.pdf` (submitted version), compiled from `paper/main.tex` (English, LaTeX, SIAM article class `siamart171218.cls` from the SIAM journals template on Overleaf, included in `paper/`). Tables and every number quoted in the text are generated from the result files by `python code/make_tables.py`, which also copies the figures into `paper/figures/`. `paper/` is self-contained, so it can be uploaded to Overleaf as it is.

**Recording.** `recording.mp4` (about 15 minutes, H.264): presentation of the project and a short walk-through of the repository.

`code/helpers.py` holds the paths, the ticker list, the sample dates and the functions shared by the notebooks.

**Running time.** Under a minute per notebook on a laptop, except notebook 06 (about 5 minutes on 8 cores); about 7 minutes for the whole pipeline. Checked on 19 December 2026 by cloning the repository into an empty folder and running notebooks 01–09 and `make_tables.py` with a fresh kernel: every result file, table and number in the paper came out identical.

**Resources.** No resources beyond Nuvolos or a standard laptop are needed: no GPU, no paid data, no API key. Internet access is needed only if a raw data file is missing.

## AI tools

Claude Code (Anthropic) was used to help write and debug parts of the code and to prepare the submission (paper structure and layout, figure style, README, clean-clone check). The full declaration is in Appendix A of the paper; code written with it is marked in comments where it is a self-contained block (e.g. `paper_style` and `save_figure` in `code/helpers.py`).

## Data

| Data | Source | Period |
|---|---|---|
| Daily prices of Rheinmetall, Leonardo, BAE Systems, Thales, Saab, Dassault Aviation, EURO STOXX 50 | Yahoo Finance via `yfinance`, adjusted for splits and dividends | 2005 – Oct 2026 |
| Daily VSTOXX, the implied volatility of the EURO STOXX 50 (planned control) | Not found on Yahoo Finance under `^V2TX` or `V2TX.DE`: the check that needs it is dropped | - |
| Daily Geopolitical Risk index: total, Acts, Threats | Caldara, D. and Iacoviello, M. (2022), "Measuring Geopolitical Risk", *American Economic Review* 112(4); data at matteoiacoviello.com/gpr.htm | 1985 – Oct 2026 |

**Licences.** The GPR data are freely available on the authors' website (matteoiacoviello.com/gpr.htm); the source to cite is Caldara and Iacoviello (2022). Yahoo Finance data are subject to Yahoo's terms of use (personal, non-commercial use); they are included here only to make the results of this course project reproducible.

The raw files used for the results are committed in `data/raw/`. Notebook 01 downloads a file only if it is missing, so the results do not change when the sources are updated.

## Design fixed in advance

These choices were written down on 12 November 2026, **before any out-of-sample forecast was computed**, so that they cannot be tuned on the test period. (Revision on 12 November 2026, still before any forecast: the target moved from squared returns to a range-based variance, because r² is a very noisy proxy. The r² version is kept as a robustness check.) Every result listed here is reported in the paper, whatever its sign. Anything added later is labelled as exploratory.

| Choice | Main specification | Robustness |
|---|---|---|
| Target | ln of mean daily variance over the next 5 trading days; daily variance = overnight gap² + Parkinson range (range-based) | same target built from squared returns r² |
| Benchmark | HAR (day, week, month), OLS, inputs on the same range-based variance | HAR + VSTOXX implied variance (only if a source is found) |
| GPR variables | ln(1 + Threats) and ln(1 + Acts), mean of calendar days t−7 … t−1 | value of day t−1; total GPR instead of the two components |
| Estimation | rolling window of 1,000 trading days, re-estimated every day; last training row is t−5 | 2,000 days; expanding window |
| Test period | 1 January 2020 to the end of the sample | 2020–2021 and 2022–2026 separately; excluding February–March 2022 |
| Forecast in levels | exp(forecast) · exp(½ · residual variance of the window) | — |
| Loss functions | QLIKE (main) and MSE | — |
| Tests | Clark-West for models that nest the HAR, Diebold-Mariano otherwise; HAC variance | — |
| High-risk days | GPR above the 90th percentile of the estimation window (no future data) | 95th percentile |
| Defence vs market | same models on the EURO STOXX 50 | — |
| Neural network | hyperparameters chosen on 2017–2019 only | — |

## Part 2: extensions, fixed on 8 December 2026 before any extension was computed

The main result (design of 12 November 2026) is: adding the lagged GPR does not improve the forecasts. The extensions below were written down **after seeing that result but before computing any of them**. They are exploratory, they are reported next to the main result and not instead of it, and every one of them is reported whatever its sign. **Rule:** no extension is added, changed or replaced after the first extension forecast has been computed. If an item cannot be carried out it is dropped and listed as dropped, not replaced by another one.

| Extension | Specification | Evaluation |
|---|---|---|
| E1. Panel of the six defence stocks | HAR and HAR + GPR (threats and acts, same variables as the main design) pooled over the six stocks, common slopes, stock-specific intercepts; same rolling window of 1,000 trading days per stock (last training row t−5); forecasts for each stock from 1 January 2020 | QLIKE and MSE ratio per stock and averaged; Clark-West test on the average over the six stocks of the per-day Clark-West term, dates available for all six, Newey-West variance with 4 lags |
| E2. Longer horizon | Same models, target = ln of the mean daily variance over the next **22** trading days; same GPR variables; last training row t−22; same window | Same losses; Clark-West with Newey-West variance with 21 lags; reported per stock and for the E1 panel |
| E3. One additional geopolitical measure | Daily count of conflict events (ACLED) for Ukraine, Russia and the countries around them, added to the HAR instead of GPR, in the same form (ln(1 + mean of calendar days t−7 … t−1)) | As in the main design. **Only if** it can be downloaded with a free account and aligned by date; otherwise E3 is dropped and the paper says so |

Tests are run for seven series (and for the panel); with the main design, the robustness checks and the extensions together, no p-value is corrected individually, so the conclusion rests on the consistency of the signs. The normalised-GPR analysis of notebook 08 was added after the main results and is exploratory in the same sense.
