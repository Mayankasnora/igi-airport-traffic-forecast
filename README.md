<p align="center">
  <img src="assets/banner.svg" width="100%" alt="IGI Airport traffic forecast. A split-flap title, a departures board listing the project's five stages, and Delhi's monthly passenger curve from 2016, through the COVID drop, to the forecast for 2027.">
</p>

<h1 align="center">Forecasting Air Traffic Demand at IGI Airport, Delhi</h1>

<p align="center">
  <b>A hybrid statistical and ML framework for capacity planning after COVID-19</b><br>
  <sub>Time-series workstream of a team capstone · December 2026</sub>
</p>

<p align="center">
  <a href="https://mayankasnora.github.io/igi-airport-traffic-forecast/"><img alt="Live deck on GitHub Pages" src="https://img.shields.io/badge/deck-live_on_GitHub_Pages-FFC233?style=for-the-badge&labelColor=0B1526"></a>
  <a href="#-control-tower"><img alt="Live test in flight to Dec 2027" src="https://img.shields.io/badge/live_test-in_flight_to_Dec_2027-2BC4BF?style=for-the-badge&labelColor=0B1526"></a>
</p>
<p align="center">
  <img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-EAF0F8?style=flat-square&logo=python&logoColor=FFC233&labelColor=0B1526">
  <img alt="statsmodels 0.15" src="https://img.shields.io/badge/statsmodels-0.15-EAF0F8?style=flat-square&labelColor=0B1526">
  <img alt="LightGBM 4.7" src="https://img.shields.io/badge/LightGBM-4.7-EAF0F8?style=flat-square&labelColor=0B1526">
  <img alt="Data: AAI Traffic News" src="https://img.shields.io/badge/data-AAI_Traffic_News-EAF0F8?style=flat-square&labelColor=0B1526">
  <img alt="No deep learning, by course scope" src="https://img.shields.io/badge/deep_learning-none%2C_by_course_scope-6F8199?style=flat-square&labelColor=0B1526">
</p>

<p align="center">
  <a href="https://mayankasnora.github.io/igi-airport-traffic-forecast/"><img src="assets/boarding-pass.svg" width="720" alt="Boarding pass from DEL to 2027, flight IG 05, 21 slides, boarding now. Select it to open the live deck."></a>
</p>

> 📢 **Ladies and gentlemen, this is your captain speaking.** Today's flight forecasts monthly **passengers**, **aircraft movements** and **freight** at Delhi's Indira Gandhi International Airport (DEL), from 354 Airports Authority of India reports covering January 2016 to October 2026. We cruise 12 months ahead, then look out to FY2034-35 to see when the airport fills up. Expect some turbulence on the route: a pandemic, a runway closure, a closed airspace and a new airport next door.

<p align="center"><img src="assets/runway.svg" width="100%" alt=""></p>

## 🛫 Departures board

| Flight | Destination | Gate | Status |
|:--|:--|:-:|:--|
| `IG 101` | [Arrivals: the answer in numbers](#-arrivals) | `A1` | 🟢 Landed |
| `IG 102` | [Board the deck: present it from your browser](#-board-the-deck) | `A2` | 🟡 **Boarding now** |
| `IG 103` | [Flight plan: how the forecasts were made](#-flight-plan) | `B1` | 🟢 Landed |
| `IG 104` | [Leaderboard: which model won](#-leaderboard) | `B2` | 🟢 Landed |
| `IG 105` | [Capacity: when the terminal fills up](#-capacity) | `B3` | 🟢 Landed |
| `IG 106` | [Lost and found: what COVID cost](#-lost-and-found) | `B4` | 🟢 Landed |
| `IG 107` | [Control tower: the live test](#-control-tower) | `C1` | 🟡 **In flight to Dec 2027** |
| `IG 108` | [Terminal map: what's in the repo](#-terminal-map) | `C2` | 🟢 Landed |
| `IG 109` | [Ground crew: run it yourself](#-ground-crew) | `C3` | 🟢 Landed |
| `IG 110` | [Data sources](#-data-sources) | `D1` | 🟢 Landed |
| `IG 111` | [Turbulence: what this can't tell you](#-turbulence) | `D2` | 🟠 Advisory |

## 🛬 Arrivals

<sub>The answer, in numbers. Every forecast uses data through October 2026.</sub>

| | Last 12 months<br><sub>Nov 2025 – Oct 2026</sub> | Next 12 months<br><sub>Nov 2026 – Oct 2027</sub> | Change |
|:--|--:|--:|--:|
| **Passengers** | 80.6M | 80.2M | **−0.4%** |
| &emsp;domestic | 58.7M | 57.2M | −2.6% |
| &emsp;international | 21.9M | 23.1M | +5.5% |
| **Aircraft movements** | 490k<br><sub>1,342 a day</sub> | 492k<br><sub>1,349 a day</sub> | **+0.5%** |
| **Freight** | 1,239k t | 1,338k t | **+8.0%** |
| &emsp;domestic | 418k t | 396k t | −5.1% |
| &emsp;international | 821k t | 942k t | +14.7% |

1. **A flat year.** Noida International Airport opened on 15 June 2026 and is taking domestic traffic (−2.6%), while international keeps growing (+5.5%). Forecasts a year ahead miss by about 5%, so this is a pause, not a decline.
2. **2025 stalled on supply, not demand.** A runway closure, the Pakistan airspace closure, Operation Sindoor and airline disruptions held traffic back. With those shocks removed, underlying growth since late 2023 is about **7–8% a year**, the same pace as before COVID.
3. **The terminal fills before the runway.** The busiest month reaches the 100M-a-year rate in **FY2031-32** in the Baseline scenario: FY2030-31 if growth is higher, never if it fades. Bigger aircraft carry the growth, so flights reach only 86% of runway capacity by FY2034-35.
4. **COVID cost 92–109 million passengers** (March 2020 – March 2022), or 1.3–1.6 years of 2019 traffic. It is mostly a lost level, not slower growth.
5. **Statistics plus machine learning wins, narrowly.** The final model averages a structural (UC) model, a SARIMA model and LightGBM. It beats every single model in the backtest (MASE 0.692 against 0.714), though not by a statistically significant margin.
6. **Freight grows faster but is harder to call.** It is forecast to rise 8.0% next year (international +14.7%). On the holdout year, though, the freight model did not beat a same-month-last-year forecast.

<p align="center"><img src="assets/runway.svg" width="100%" alt=""></p>

## 🎫 Board the deck

The 21-slide presentation runs straight from GitHub Pages, so there is nothing to download or install. Open it, press <kbd>F</kbd> for full screen, and present.

<p align="center">
  <a href="https://mayankasnora.github.io/igi-airport-traffic-forecast/"><b>▶&nbsp; Board the live deck</b></a>
</p>

| To | Press |
|:--|:--|
| go forward | <kbd>→</kbd> <kbd>↓</kbd> <kbd>Space</kbd> <kbd>Enter</kbd> <kbd>Page Down</kbd>, or click |
| go back | <kbd>←</kbd> <kbd>↑</kbd> <kbd>Backspace</kbd> <kbd>Page Up</kbd>, or click the left quarter of the screen |
| jump to the first or last slide | <kbd>Home</kbd> <kbd>End</kbd> |
| go full screen | <kbd>F</kbd> |
| present from a phone or tablet | swipe left or right |
| open a given slide | add `#` and the slide number to the link, e.g. [`#17`](https://mayankasnora.github.io/igi-airport-traffic-forecast/presentation/igi_forecast_deck.html#17) opens the forecast board |

Many slides build in steps, and each press reveals the next one. The deck scales to fit any screen and follows your system's reduced-motion setting. It is a single self-contained file, [`presentation/igi_forecast_deck.html`](presentation/igi_forecast_deck.html), so a downloaded copy also works offline in any modern browser.

<table>
  <tr>
    <td width="50%" valign="top"><a href="https://mayankasnora.github.io/igi-airport-traffic-forecast/presentation/igi_forecast_deck.html#1"><img src="assets/slides/slide-01-intro.jpg" alt="Slide 1: the title slide, with a departures board"></a><br><sub><b>SLIDE 01</b> · How many passengers, flights and tonnes of cargo?</sub></td>
    <td width="50%" valign="top"><a href="https://mayankasnora.github.io/igi-airport-traffic-forecast/presentation/igi_forecast_deck.html#5"><img src="assets/slides/slide-05-covid-break.jpg" alt="Slide 5: COVID was a break, not a dip"></a><br><sub><b>GATE 04</b> · COVID was a break, not a dip</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="https://mayankasnora.github.io/igi-airport-traffic-forecast/presentation/igi_forecast_deck.html#6"><img src="assets/slides/slide-06-2025-stall.jpg" alt="Slide 6: 2025 stalled on supply shocks, not weak demand"></a><br><sub><b>GATE 05</b> · 2025 stalled on supply shocks, not weak demand</sub></td>
    <td width="50%" valign="top"><a href="https://mayankasnora.github.io/igi-airport-traffic-forecast/presentation/igi_forecast_deck.html#10"><img src="assets/slides/slide-10-the-test.jpg" alt="Slide 10: Rules first, results second"></a><br><sub><b>GATE 09</b> · Rules first, results second</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="https://mayankasnora.github.io/igi-airport-traffic-forecast/presentation/igi_forecast_deck.html#15"><img src="assets/slides/slide-15-leaderboard.jpg" alt="Slide 15: Three models, one combined forecast"></a><br><sub><b>GATE 14</b> · Three models, one combined forecast</sub></td>
    <td width="50%" valign="top"><a href="https://mayankasnora.github.io/igi-airport-traffic-forecast/presentation/igi_forecast_deck.html#17"><img src="assets/slides/slide-17-forecast-board.jpg" alt="Slide 17: International up, domestic down, in every measure"></a><br><sub><b>GATE 16</b> · International up, domestic down, in every measure</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="https://mayankasnora.github.io/igi-airport-traffic-forecast/presentation/igi_forecast_deck.html#18"><img src="assets/slides/slide-18-capacity.jpg" alt="Slide 18: The terminal fills before the runway"></a><br><sub><b>GATE 17</b> · The terminal fills before the runway</sub></td>
    <td width="50%" valign="top"><a href="https://mayankasnora.github.io/igi-airport-traffic-forecast/presentation/igi_forecast_deck.html#19"><img src="assets/slides/slide-19-covid-cost.jpg" alt="Slide 19: COVID cost 92 to 109 million passengers"></a><br><sub><b>GATE 18</b> · COVID cost 92–109 million passengers</sub></td>
  </tr>
</table>

<p align="center"><sub>Select a slide to open the deck at that slide.</sub></p>

<p align="center"><img src="assets/runway.svg" width="100%" alt=""></p>

## 🧭 Flight plan

<sub>How the forecasts were made, and how the test was kept honest.</sub>

```mermaid
flowchart TB
    subgraph CHECKIN["CHECK-IN · the data"]
        direction LR
        A["354 AAI Traffic News PDFs<br/>Jan 2016 – Oct 2026"]:::data --> B["parse_aai.py<br/>9 series × 130 months"]:::data
        X["METAR fog · weather · holidays<br/>FRED macro · 12 events"]:::data --> C["01 · EDA<br/>hypotheses to test"]:::step
        B --> C
    end
    subgraph SECURITY["SECURITY · the backtest"]
        direction LR
        D["02–05 · 15 models<br/>COVID designs A, B, C"]:::step --> E["Rolling-origin CV<br/>19 start months × 1–12 ahead"]:::step --> F["Choice frozen<br/>combo_ols"]:::gate --> G["06 · Holdout year<br/>scored once"]:::gate
    end
    subgraph TAKEOFF["TAKE-OFF · the answers"]
        direction LR
        H["07 · Forecasts to Dec 2027<br/>capacity to FY2034-35"]:::out --> K["Live test<br/>frozen with SHA-256"]:::gate
        I["03 · What COVID cost"]:::out
        J["08 · Freight"]:::out
    end
    CHECKIN --> SECURITY --> TAKEOFF
    classDef data fill:#0C1422,stroke:#2BC4BF,stroke-width:2px,color:#EAF0F8
    classDef step fill:#0C1422,stroke:#A7B6CC,stroke-width:1px,color:#EAF0F8
    classDef out fill:#0C1422,stroke:#FFC233,stroke-width:2px,color:#EAF0F8
    classDef gate fill:#FFC233,stroke:#FFC233,color:#14110A
    style CHECKIN fill:#0B1526,stroke:#2BC4BF,color:#EAF0F8
    style SECURITY fill:#0B1526,stroke:#A7B6CC,color:#EAF0F8
    style TAKEOFF fill:#0B1526,stroke:#FFC233,color:#EAF0F8
```

**Three ways to handle COVID.** Every model was trained in each design where it made sense:

| Design | Training data | Verdict |
|:-:|:--|:--|
| **A** | after COVID only, from April 2022 | too little history: every A model did worse than seasonal naive |
| **B** | all years, with the COVID months (March 2020 – March 2022) left out | **won**: it beats A, significantly so at 12 months ahead |
| **C** | all years, with COVID dummy variables | the COVID swings stayed in the errors: worse than seasonal naive |

**Rules of the road.**

- **Target:** the log of each month's value per day, so months of different length compare fairly.
- **Backtest:** rolling origin, with 19 start months (March 2024 – September 2025), each forecasting 1–12 months ahead for 6 series: 972 forecasts per model.
- **Scores:** MASE (error relative to a same-month-last-year forecast), MAPE, and how often the 80% and 95% ranges contain what happened. Diebold–Mariano tests check whether gaps between models are significant.
- **No peeking:** leakage tests confirm that no model ever saw data after its start month, and the selection rules were written down before any result was seen.
- **Frozen before the exam:** the final choice was saved to `model_selection.json` before the holdout year (November 2025 – October 2026) was scored, once.
- **Final model, `combo_ols`:** the equal-weight average, in log space, of the UC model (`uc_B`), LightGBM (`lgbm`) and the airline SARIMA model (`airline_B`), reconciled so that domestic + international = total.

The EDA's job was to propose hypotheses. The backtest decided which of them made it into the model (slide 14, *The EDA proposed, the backtests decided*).

## 🏆 Leaderboard

<sub>Backtest results: 972 forecasts per model. Lower MASE is better. A well-calibrated 80% range contains about 80% of outcomes.</sub>

| | Model | What it is | MASE | Inside 80% range |
|:-:|:--|:--|--:|--:|
| 🥇 | **`combo_ols`** | **final: UC + LightGBM + SARIMA, reconciled** | **0.692** | 88% |
| 🥈 | `uc_B` | unobserved components (structural) | 0.714 | 82% |
| 🥉 | `lgbm` | global LightGBM | 0.744 | 92% |
| 4 | `airline_B` | SARIMA (0,1,1)(0,1,1)₁₂ | 0.750 | 83% |
| 5 | `sarima_auto_B` | auto-selected SARIMA | 0.751 | 82% |
| 6 | `uc_B_events` | UC with event dummies | 0.776 | 78% |
| 7 | `ets_damped` | exponential smoothing, damped trend | 0.779 | 34% |
| 8 | `hybrid_uc_lgbm` | LightGBM correcting UC's errors | 0.796 | 79% |
| 9 | `uc_B_llt` | UC with a local linear trend | 0.801 | 83% |
| 10 | `seasonal_naive` | same month last year | 0.904 | 82% |

<details>
<summary>The rest of the field: VAR, Prophet, and designs A and C</summary>

| | Model | MASE | Inside 80% range |
|:-:|:--|--:|--:|
| 11 | `var` | 0.968 | 65% |
| 12 | `prophet_B` | 0.984 | 40% |
| 13 | `airline_A` | 0.990 | 65% |
| 14 | `airline_C` | 1.037 | 100% |
| 15 | `uc_A` | 1.080 | 50% |
| 16 | `prophet_A` | 2.068 | 54% |

</details>

**What machine learning adds is variety, not accuracy on its own.** LightGBM is weaker 1–3 months ahead but stronger 12 months ahead and during the 2025 shocks. Its errors are the least like the UC model's (correlation 0.82, against 0.97 for SARIMA), which is why it helps the combination.

**The exam: one holdout year, scored once.**

| Model | Holdout MASE | Average error |
|:--|--:|--:|
| `airline_B` | **0.668** | 4.1% |
| `uc_B` | 0.749 | 4.6% |
| **`combo_ols` (final)** | 0.768 | 4.7% |
| seasonal naive | 0.833 | 4.9% |
| `lgbm` | 0.969 | 5.8% |
| `uc_B_events` | 1.324 | 8.6% |

The final model passed the exam but did not top it. SARIMA and UC did better on this one year, and LightGBM pulled the combination down. Twelve months from one start month are weak evidence next to 19 start months, and the choice was frozen before the exam, so it stands.

## 🚧 Capacity

<sub>When does IGI run out of room? Capacity is about 100M passengers a year and about 2,000 flights a day.</sub>

**Today:** passengers fill 81% of terminal capacity, and the busiest month (February 2026, 248,585 passengers a day) reached 91%. Flights use 67% of runway capacity.

| Scenario | Passenger growth a year<br><sub>domestic / international</sub> | Passengers in FY2034-35<br><sub>median (80% range)</sub> | Busiest month reaches capacity | Annual total reaches 100M |
|:--|:-:|:-:|:-:|:-:|
| **Baseline** (model trend) | 4.4% / 4.3% | 110M (77–157) | **FY2031-32** | FY2032-33 |
| Recovery (shocks removed) | 6.3% / 5.6% | 123M (92–167) | FY2030-31 | FY2031-32 |
| Noida takes ⅓ of domestic growth | 4.2% / 5.6% | 111M (89–141) | FY2030-31 | FY2032-33 |
| Airspace reopens (from FY2027-28) | 6.3% / 5.6%, plus a +10.6% international step | 127M (94–172) | FY2029-30 | FY2030-31 |
| Damped (growth fades) | Baseline, halving every 9 months | 84M (80–88) | not by FY2034-35 | not by FY2034-35 |

<sub>4,000 simulated paths per scenario. The ranges cover growth-rate uncertainty only.</sub>

- **Size the terminal for the busiest month.** It hits the 100M-a-year rate one to two years before the annual total does.
- **Noida's relief is temporary.** The busiest month is back above 90% by FY2028-29 in every growth scenario.
- **The runway has room while aircraft keep getting bigger.** In the Baseline, the busiest month's flights reach 86% of capacity by FY2034-35. Only 15–34% of simulated paths reach 2,000 flights a day by then.
- **Growth decides the answer more than any model choice.** If growth fades, traffic levels off near 84M and capacity is never reached.

## 🧳 Lost and found

<sub>What COVID cost, measured against a world without it.</sub>

**COVID cost 92–109 million passengers** between March 2020 and March 2022: 1.3–1.6 years of 2019 traffic, of which 64–77M domestic and 27–30M international.

Four models were fitted to January 2016 – February 2020 only, then projected forward as "no-COVID" paths (1,000 simulated paths each). Jet Airways' 2019 collapse stays in as a permanent step, so the comparison removes COVID, not Jet.

| No-COVID model | Passengers lost, Mar 2020 – Mar 2022<br><sub>median (80% range)</sub> |
|:--|:-:|
| ETS, damped trend | 92M (75–112) |
| SARIMA + Jet step | 105M (83–132) |
| UC + Jet step | 106M (84–132) |
| ETS, undamped trend | 109M (88–132) |

**Mostly a lost level, not slower growth.** With the 2025–26 shocks removed, underlying growth since late 2023 is about 7–8% a year in every model, the same as in 2016–19 (7.2%). The EDA's quick estimate of 95M sits inside the range, and handling Jet Airways differently moves the total by only about 3M.

<p align="center"><img src="assets/runway.svg" width="100%" alt=""></p>

## 🗼 Control tower

<sub>The real test: forecasts frozen before the data existed.</sub>

On **3 December 2026**, before AAI published November's figures, the final forecasts were frozen to file, each with a SHA-256 hash in a manifest. They will be scored month by month as AAI publishes November 2026 to December 2027.

| Frozen file | Forecasts | Model | Frozen at |
|:--|:--|:--|:-:|
| [`live_test_forecasts.csv`](data/processed/live_test_forecasts.csv) | 84: passengers and movements, 6 series × 14 months | `combo_ols` | 21:47 |
| [`live_test_freight.csv`](data/processed/live_test_freight.csv) | 42: freight, 3 series × 14 months | `uc_F_mint` | 22:17 |

**Check that they haven't changed.** Run this from the repo folder:

```bash
sha256sum data/processed/live_test_*.csv
# Windows PowerShell: Get-FileHash data/processed/live_test_*.csv
```

You should see:

```text
92ecef74fa1121885030403d73ff6c3a6bcde54fc2321bdc91b65ebbc77408e5  live_test_forecasts.csv
57daa09eb8dbd0fa3521b9f9a0b041f9381d1a240b87bde1670e1b7672fefb50  live_test_freight.csv
```

The repo keeps every file byte for byte (see [`.gitattributes`](.gitattributes)), so a fresh clone gives the same hashes.

**Score them as each month arrives.**

1. Download that month's AAI Traffic News annexures II–IV into `data/raw/aai_traffic_news/`.
2. Run `python scripts/parse_aai.py` to rebuild the monthly series.
3. Run `python scripts/score_live_test.py`. It checks both hashes, then prints each month's error, MASE, MAPE and interval coverage.

**Scored so far:** 0 of 14 months. The first arrival is AAI's November 2026 release.

## 🏢 Terminal map

```text
.
├── index.html                        GitHub Pages entry: opens the deck
├── presentation/
│   └── igi_forecast_deck.html        the 21-slide deck, one self-contained file
├── notebooks/                        saved with outputs; sources in notebooks/src/
│   ├── 01_eda.ipynb                  exploratory analysis: the hypotheses
│   ├── 02_baselines_cv.ipynb         baselines and the rolling-origin backtest
│   ├── 03_covid_counterfactual.ipynb what COVID cost
│   ├── 04_component_model.ipynb      the UC model and event effects
│   ├── 05_challengers.ipynb          Prophet, auto-SARIMA, VAR, LightGBM, hybrid
│   ├── 06_evaluation.ipynb           combination, reconciliation, frozen choice, holdout
│   ├── 07_forecasts_capacity.ipynb   final forecasts, capacity scenarios, live test
│   └── 08_freight.ipynb              freight, the stretch goal
├── scripts/
│   ├── parse_aai.py                  AAI PDFs → monthly series
│   ├── build_exog.py                 weather, fog hours, holidays, macro
│   ├── build_events.py               the 12-event calendar, two sources per event
│   ├── ts_lib.py                     shared library: backtest, models, reconciliation, scenarios
│   ├── score_live_test.py            scores the frozen forecasts
│   ├── py2nb.py                      builds a notebook from its source
│   └── plot_overview.py              draws reports/igi_overview.png
├── data/
│   ├── README.md                     every source, file and column
│   ├── raw/                          354 AAI PDFs, METAR, Open-Meteo, FRED, holidays, events
│   └── processed/                    model-ready data, backtests, forecasts, live test
├── reports/
│   ├── eda_summary.md                what the EDA found
│   ├── modelling_plan.md             method and decision log
│   ├── modelling_findings.md         every result in one place
│   ├── context_research.md           events, capacity and data checks
│   └── figures/                      32 charts: eda_00–14 and model_01–17
├── assets/                           README graphics and slide previews
└── requirements.txt
```

## 🦺 Ground crew

<sub>Run it yourself.</sub>

Every notebook is saved with its outputs, so you can read the whole analysis on GitHub without running anything. To run it yourself (tested with Python 3.13 on Windows 11):

```bash
git clone https://github.com/Mayankasnora/igi-airport-traffic-forecast.git
cd igi-airport-traffic-forecast
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Rebuild the data from the raw files. This step is optional, because `data/processed/` is already in the repo.

```bash
python scripts/parse_aai.py        # 354 AAI PDFs -> data/processed/igi_monthly*.csv
python scripts/build_exog.py       # weather, fog, holidays, macro -> data/processed/exog_monthly.csv
python scripts/build_events.py     # event calendar -> data/raw/events_calendar.csv
```

Re-run the notebooks in order, from `01` to `08`:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

> [!WARNING]
> `06_evaluation` re-scores the holdout and rewrites `model_selection.json`, so re-run it only on purpose. `07` and `08` always forecast from October 2026 and never overwrite the frozen live-test files.

To change a notebook, edit its source in `notebooks/src/`, then rebuild it with `python scripts/py2nb.py notebooks/src/02_baselines_cv.py notebooks/02_baselines_cv.ipynb`.

## 📡 Data sources

<sub>All downloaded from the original public sources in December 2026. Every file and column is described in <a href="data/README.md"><code>data/README.md</code></a>.</sub>

| Source | What was used | Role |
|:--|:--|:--|
| [Airports Authority of India, Traffic News](https://www.aai.aero/en/business-opportunities/aai-traffic-news) | Annexures II–IV, row "Delhi (DIAL)": 354 PDFs → 9 series × 130 months, January 2016 – October 2026 | **the targets** |
| [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/), METAR archive, station VIDP | 187,319 half-hourly visibility reports | fog hours |
| [Open-Meteo](https://open-meteo.com/) historical weather (ERA5) | daily temperature, rain, humidity and wind, January 2016 – November 2026 | weather |
| Python [`holidays`](https://pypi.org/project/holidays/) package | 214 Indian public holidays, including Diwali, Holi and Eid | calendar |
| [FRED](https://fred.stlouisfed.org/) | jet fuel price, Brent crude, rupees per dollar, India CPI | macro |
| Hand-built event calendar | 12 events with two sources each: Jet Airways, Go First, the Pakistan airspace closure, Operation Sindoor, runway 10/28, Noida airport and more | shocks |

The parsed series were checked against 7 figures published elsewhere. The largest gap is 0.19%.

## 🌀 Turbulence

<sub>What this forecast cannot tell you.</sub>

- **One holdout year.** Its twelve correlated months come from one start month and are dominated by two events no model could know about. The 19-start-month backtest is the better guide to ranking, and the live test adds evidence every month.
- **The ranges cover growth-rate uncertainty only.** New shocks such as pandemics, airspace closures and airline failures are not in them, so the real uncertainty is larger.
- **Capacity figures are approximate public figures:** about 100M passengers a year after Phase 3A and about 2,000 movements a day. No official hourly capacity is published.
- **Key assumptions:** Noida takes one third of domestic growth, the Pakistan airspace reopens in April 2027 (in that scenario only), and the busiest month runs 1.076 times the average.
- **Monthly data only.** Hourly peaks, which drive terminal and runway design, are not modelled.
- **Freight failed its holdout** (MASE 1.29, against 1.19 for seasonal naive), and its forecast leans on two months of strong international growth.
- **No deep learning,** by course scope. LightGBM is the only machine-learning model.

<p align="center"><img src="assets/runway.svg" width="100%" alt=""></p>

<p align="center">
  <sub>✈&nbsp; Thank you for flying <b>IGI Forecast Air</b>. Please check the overhead bins for unscored forecasts. &nbsp;✈</sub><br>
  <sub>Traffic data: Airports Authority of India, Traffic News · time-series workstream of a team capstone, December 2026</sub>
</p>
