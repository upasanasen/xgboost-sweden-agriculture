# Swedish cereal yields from official data

County-level forecasts for winter wheat, spring barley and oats using Statistics Sweden harvest records and SMHI weather. Every number below comes from `outputs/model_comparison.csv`, `outputs/drought_2018_summary.csv` and `outputs/forecast_2050_summary.csv` after the real-data pipeline run.

**Shareable case study:** [outputs/case_study.pdf](outputs/case_study.pdf) · [outputs/case_study.html](outputs/case_study.html)

![2018 drought backtest](outputs/figures/drought_2018_compact.png)

## What this repository does

- Fetches official hectare yields (`kg/ha`) for 1965–2025 from SCB table `SkordarL2`.
- Fetches SMHI monthly and daily temperature and precipitation, aggregates them to counties, and documents ERA5-Land gap fills.
- Aligns each harvest year to the crop’s growing season.
- Trains through 2004 and tests on 2005–2025. No random year splits.
- Benchmarks Ridge, Random Forest and regularized XGBoost against county mean, last-5-year mean and linear trend.
- Backtests the 2018 drought, explains weather drivers with SHAP, and issues 2050s climate-only forecasts under SMHI RCP4.5 and RCP8.5.

Streamlit is intentionally not included.

## Data provenance

| Item | Source |
|---|---|
| Yields | [SCB SkordarL2](https://api.scb.se/OV0104/v1/doris/en/ssd/START/JO/JO0601/SkordarL2); Jordbruksverket `JO0601J01` is the documented fallback |
| Weather observations | [SMHI metobs API](https://opendata-download-metobs.smhi.se/api/version/1.0.json): monthly temperature (22), monthly precipitation (23), daily temperature (2), daily precipitation (5) |
| Gap fill | ERA5 / ERA5-Land via [Open-Meteo archive](https://archive-api.open-meteo.com/v1/archive), used only where station history is thin |
| 2050s climate | [SMHI Climate Change Scenario Tool](https://www.smhi.se/en/climate/tools-and-inspiration/climate-change-scenario/climate-change-scenario-tool) county ensembles for RCP4.5 and RCP8.5, 2041–2070, with 10th–90th percentile spread |

Units are explicit: yield `kg/ha`, temperature `°C`, precipitation `mm`.

### County harmonization

Sweden’s 21 modern counties are the modelling geography.

- Through 1996, Skåne is the production-weighted merge of former Kristianstad and Malmöhus.
- Through 1997, Västra Götaland is the production-weighted merge of former Göteborg och Bohus, Älvsborg and Skaraborg.
- Production-weighted yield = `1000 * sum(production_tonnes) / sum(area_ha)`, with `area_ha = 1000 * production_tonnes / yield_kg_ha`.
- Official missing values stay missing. Winter wheat is absent from Västernorrland, Jämtland, Västerbotten and Norrbotten in the official series and is never imputed.
- Five harvest records with SCB yield standard error ≥ 15% are flagged and excluded from model fitting. Early years often have no published standard error; those rows are kept and flagged `se_unavailable`.

The harmonized file has 3,264 county × crop × year yields. After growing-season climate matching, the model frame has 3,257 rows.

### Growing-season alignment

- Winter wheat, harvest year `t`: autumn Sep–Nov of `t-1`, winter Dec `t-1`–Feb `t`, spring/summer Mar–Aug of `t`.
- Spring barley and oats, harvest year `t`: Apr–Aug of `t`.

## Validation design

- Train: 1965–2004
- Test: 2005–2025
- Hyperparameters: expanding-window checks inside the training period (validate 1995–1999 and 2000–2004)
- Technology context: county last-five-year mean yield from harvests strictly before year `t`
- Weather features: May–July and spring precipitation anomalies, heat-stress days (daily mean > 20 °C), dry-spell anomalies, GDD > 5 °C, and winter temperature for winter wheat
- Climate anomalies are measured against each county’s training-period climate

## Out-of-time test results, 2005–2025

MAE is in `kg/ha`. MAE % uses the crop’s 2005–2025 mean yield. Values are rounded from `outputs/model_comparison.csv`.

| Crop | County mean | Last-5 MA | Linear trend | Ridge | Random Forest | XGBoost | XGB MAE % | XGB anomaly R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Winter wheat | 1,496 | 1,033 | 1,055 | 926 | **881** | 886 | 14.8% | −0.17 |
| Spring barley | 837 | 663 | 919 | 612 | **599** | 606 | 15.8% | −0.01 |
| Oats | 741 | 620 | 780 | 608 | **598** | 618 | 16.5% | 0.08 |

Weather-aware models beat the three simple baselines on every crop. Random Forest has the lowest test MAE; XGBoost is within 20 kg/ha. Anomaly R² is near zero: most of the kg/ha skill comes from the recent yield level, and weather adds a smaller correction.

## 2018 drought backtest

Official yields fell sharply in 2018. The table compares XGBoost with the last-five-year baseline, which is the relevant non-weather forecast after a run of high-yield years.

| Crop | Counties | Actual mean | XGBoost mean | Last-5 mean | XGBoost MAE | Last-5 MAE |
|---|---:|---:|---:|---:|---:|---:|
| Oats | 15 | 2,269 | 3,160 | 3,812 | 968 | 1,544 |
| Spring barley | 21 | 2,689 | 3,123 | 3,549 | 854 | 1,026 |
| Winter wheat | 15 | 4,199 | 5,361 | 5,365 | 1,188 | 1,175 |

XGBoost moves oats and spring barley toward the observed 2018 collapse. Winter wheat stays close to the last-five-year baseline: 2018 heat and May–July rainfall were outside the 1965–2004 training envelope, and the historical winter-wheat drought response was smaller than the 2018 loss. County-level detail is in `outputs/figures/drought_2018_backtest.png`.

## 2050s climate-only forecast

Forecasts use SMHI county RCP4.5 and RCP8.5 ensembles for 2041–2070, applied as deltas to 2015–2024 analog weather. Technology is held at the 2015–2024 mean yield, so the percentages are climate-only effects. Only county × crop pairs with official recent harvests are included.

| Crop | Scenario | Counties | 2015–2024 baseline | 2050s climate-only | Change | Ensemble range |
|---|---|---:|---:|---:|---:|---|
| Winter wheat | RCP4.5 | 17 | 6,080 | 6,428 | +5.7% | −2.7% to +8.1% |
| Winter wheat | RCP8.5 | 17 | 6,080 | 6,507 | +7.0% | −2.3% to +8.1% |
| Spring barley | RCP4.5 | 21 | 3,861 | 3,711 | −3.9% | −6.7% to −4.1% |
| Spring barley | RCP8.5 | 21 | 3,861 | 3,711 | −3.9% | −7.7% to −4.4% |
| Oats | RCP4.5 | 19 | 3,695 | 3,501 | −5.3% | −9.5% to −2.9% |
| Oats | RCP8.5 | 19 | 3,695 | 3,487 | −5.6% | −11.1% to −3.0% |

SMHI publishes these county series as RCP4.5 and RCP8.5. They are the official Swedish regional brackets used here for the requested SSP2-4.5 / SSP5-8.5 comparison. Ensemble ranges combine the SMHI 10th–90th percentile climate spread with the model response.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/fetch_real_data.py
python scripts/pipeline.py
python scripts/make_case_study.py
```

`fetch_real_data.py` caches official downloads under `data/real/`. The pipeline writes metrics, SHAP tables, forecasts and figures under `outputs/`. Chrome or Chromium is used only to print `outputs/case_study.html` to PDF.

## Limitations

- County weather is a spatial average, not a field observation.
- Early SCB standard errors are often unpublished.
- The models do not represent irrigation, variety change or other adaptation.
- 2018 winter wheat is a hard out-of-sample drought test; the weather correction is small for that crop.
- 2050s results are climate-only statistical scenarios, not farm-level advice.

## License

Code: MIT. Figures and case study: CC BY 4.0.
