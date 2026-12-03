# IGI Airport: Context Research (anomalies, capacity, 2025–26 stall)

This report answers the three open questions from the EDA. Research was done in December 2026 from operator releases, government releases, rating agencies and news reports. Every event used in modelling has two sources, stored in [`data/raw/events_calendar.csv`](../data/raw/events_calendar.csv) (built by [`scripts/build_events.py`](../scripts/build_events.py)). The notebook sections are 1.2, 11.1, 11.2 and 13 of [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb). Figure: `reports/figures/eda_14_event_timeline.png`.

## 1. Our data matches independently published figures

| Metric | Reported | Reported by | Our AAI data |
|---|---|---|---|
| Apr 2025 total passengers | 6,674,293 | GMR monthly release | 6,674,293 |
| Q2 FY26 (Jul–Sep 2025) passengers | 17.6M, −7.5% | GMR (via Infralive) | 17.58M, −7.54% |
| FY2024-25 passengers | 79.2M | India Ratings | 79.26M |
| FY2025-26 passengers | 78.7M | India Ratings | 78.70M |
| H1 FY27 (Apr–Sep 2026) passengers | 38.5M, +5% | DIAL (via Daily Pioneer) | 38.50M, +5.02% |
| CY2025 passengers | ~78M | Business Today | 78.15M |
| Oct 2026 domestic, YoY | −1.7% | DIAL management (India Ratings) | −1.69% |

The largest gap is 0.19%, and the reported figures are rounded. The AAI-derived dataset can be cited with confidence.

## 2. The five non-COVID anomalies

| Month | Series | Deviation from trend | Cause | Status | Model treatment |
|---|---|---|---|---|---|
| Apr 2018 | Domestic and total passengers | +5.6% / +4.8% | No IGI-specific event. National domestic traffic was **+26% YoY** in April 2018 (DGCA), during the low-fare boom. Delhi total was +16.8% YoY | Explained (market-wide) | None; keep the data point |
| Jun 2023 | Domestic movements | −3.6% | **Go First** stopped flying on 3 May 2023 and never resumed. Delhi was one of its two main bases | Verified | `ev_go_first` pulse (May–Jun 2023) |
| Apr 2025 | International passengers | +4.6% | **No event found.** Most likely a smoothing artefact: the May–Oct 2025 disruptions pull the STL trend down, so April looks high against it | Unexplained, probably not real | None; re-check after the trend is re-estimated with event dummies |
| May 2025 | Domestic and total passengers | −5.7% / −4.7% | **Operation Sindoor**: up to 32 northern and western airports closed 7–15 May 2025. Delhi stayed open, but routes to the closed airports were cancelled | Verified | `ev_op_sindoor` pulse |
| Aug 2025 | Domestic and total movements | −5.5% / −4.0% | **Runway 10/28 closed** for a CAT-III upgrade, 15 Jun–25 Oct 2025. About 114 daily flights (~7.5%) were cancelled | Verified | `ev_runway_1028` pulse |

## 3. Capacity

| Item | Figure | Source | Our data |
|---|---|---|---|
| Passenger capacity | **~100 MPPA** after Phase 3A (up from ~70); expanded T1 = 40 MPPA | GMR, AECOM | Last 12 months 80.6M → **~81% utilisation** |
| Runways | **4** since 14 Jul 2023 (4th runway + Eastern Cross Taxiway) | PIB, Business Today | — |
| Daily movements | Officials cited ~1,400–1,500/day rising toward **~2,000/day** (figures vary by source) | PIB, Construction World | Last 12 months **1,342/day (67%)**; busiest month Feb 2026, 1,416/day (71%) |
| Hourly arrivals | 45/hr; 31–32/hr with runway 10/28 closed | Business Today | — |
| Official declared hourly capacity | **Not found** in public sources | — | — |

**Conclusion:** IGI is not capacity-constrained on an annual basis. The terminals have about 20% headroom and the runways about 30%. Peak hours may still be tight, but that cannot be checked with monthly data. If the team needs an official declared slot capacity, the source is the DIAL/AERA tariff order or a direct request to DIAL.

## 4. Why growth stalled in 2025–26

CY2025 was +0.4% and FY2025-26 was −0.7%. The cause is a **cluster of supply shocks in Apr–Dec 2025**, not weaker demand and not a full airport:

| Event | Dates | Effect | Dummy |
|---|---|---|---|
| Runway 10/28 temporary closure | Apr – early May 2025 | Delays (arrivals 45 → 31–32/hr). Ministry ordered it reopened on 21 Apr | context only |
| Terminal 2 closed for renovation | 15 Apr – 25 Oct 2025 | Domestic flights squeezed into T1 | context only |
| **Pakistan airspace closure** | 24 Apr 2025 onward (renewed monthly) | Longer, costlier routes to Europe and North America; Air India worst hit | `ev_pak_airspace` step |
| **Operation Sindoor** | 7–15 May 2025 | Domestic routes to closed airports cancelled | `ev_op_sindoor` pulse |
| **Air India AI171 crash** | 12 Jun 2025; cuts to mid-July | 15% cut in widebody international flights | `ev_ai_widebody_cuts` pulse |
| **Runway 10/28 CAT-III upgrade** | 15 Jun – 25 Oct 2025 | ~114 daily flights cancelled. GMR blames Q2 FY26 −7.5% on this plus airspace | `ev_runway_1028` pulse |
| **IndiGo FDTL meltdown** | early Dec 2025 | Mass cancellations after new crew-duty rules; Delhi hardest hit | `ev_indigo_fdtl` pulse |

**Context:** ICRA called FY26 India's slowest passenger growth since COVID, so part of the slowdown is industry-wide.

**Recovery:** after the runway and T2 reopened (26 Oct 2025), traffic recovered. H1 FY27 (Apr–Sep 2026) was a record 38.5M, +5%.

**New risk:** **Noida International Airport** (Jewar) began commercial flights on 15 Jun 2026, domestic only. India Ratings flags it as a possible drag on Delhi domestic traffic. Oct 2026 domestic was −1.7%, which management attributes to airline route rationalisation. The `ev_noida_open` step dummy is mostly a **scenario lever**, because there are only five months of data after it.

## 5. What changes for modelling

- Use the event dummies in `data/processed/igi_model_ready.csv` (`ev_*`, 8 columns) in every model that accepts regressors (UnobservedComponents, SARIMAX, Prophet, XGBoost).
- `ev_jet_airways` is 1 for the whole post-COVID period, so use it only in the pre-COVID counterfactual model.
- Re-estimate the post-COVID trend **with** the 2025 dummies. Without them, the 2025 shocks are mistaken for a permanent slowdown and the forecast trend is biased downward.
- Capacity scenarios: compare forecasts with 100 MPPA and ~2,000 movements/day under (a) the recovery trend, (b) a damped trend and (c) a Noida diversion of domestic growth.
- Caveats:
  - The latest extension of the Pakistan airspace closure was not verified; check the current NOTAM before forecasting international traffic.
  - The Noida opening date is consistent across news reports but was not checked against an official release.

## Sources

**Operator, government and rating agencies**
- GMR, Apr 2025 traffic: https://www.moneyworks4me.com/company/news/index/id/744296
- GMR Q2 FY26 (Infralive): https://infralive.com/web/delhi-airport-operator-reports-7-5-decline-in-q2-traffic-heres-why/
- India Ratings on DIAL: https://www.indiaratings.co.in/pressrelease/c76moo09rdotof6pb75fmxwq/delhiinternationalairport
- DIAL H1 FY27 (Daily Pioneer): https://dailypioneer.com/delhi/delhi-airport-records-highest-ever-h1-passenger-traffic-at-385-million
- ICRA FY26 outlook (Business Standard): https://www.business-standard.com/industry/aviation/airport-passenger-traffic-domestic-international-fy26-icra-post-covid-125093000425_1.html
- DGCA April 2018 domestic traffic (Business Standard): https://www.business-standard.com/article/news-ians/india-s-april-domestic-air-passenger-traffic-up-26-118051701004_1.html
- Delhi +16.8% YoY in April 2018 (Payload Asia): https://payloadasia.com/?p=30685
- CY2025 ranking (Business Today): https://www.businesstoday.in/india/story/delhi-igi-airport-handled-78-million-passengers-in-2025-beats-seoul-paris-and-los-angeles-550229-2026-08-20

**Capacity**
- GMR, expanded T1: https://www.gmrgroup.in/media/prime-minister-shri-narendra-modi-inaugurates-delhi-airport39s--expanded-integrated-terminal-1.aspx
- AECOM, Phase 3A: https://aecom.com/projects/delhi-indira-gandhi-international-airport-phase-3a-development
- PIB, 4th runway: https://pib.gov.in/PressReleasePage.aspx?PRID=1939538
- Construction World, ~2,000 flights/day: https://www.constructionworld.in/transport-infrastructure/aviation-and-airport-infra/delhi-airport-s-new-runway-boosts-daily-flights-to-2-000/42545
- Business Today, runway halt and arrival rates: https://www.businesstoday.in/india/story/delhi-airport-halts-runway-upgrades-amid-widespread-flight-delays-472924-2025-04-21

**Event sources:** two per event, listed in the `source_1` / `source_2` columns of `data/raw/events_calendar.csv`.
