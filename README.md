# Nordic crop yields from official data

County and regional forecasts for Sweden and Denmark. Every number below comes from the pipeline outputs after the real-data run: `outputs/sweden_original_model_comparison.csv`, `outputs/model_comparison.csv`, `outputs/drought_2018_ablation.csv`, `outputs/drought_2018_summary.csv`, `outputs/quantile_interval_coverage.csv` and `outputs/forecast_2050_summary.csv`.

**Shareable case study:** [outputs/case_study.pdf](outputs/case_study.pdf) · [outputs/case_study.html](outputs/case_study.html)

![2018 drought upgrade](outputs/figures/drought_2018_upgrade.png)

## What this repository does

- Reproduces the original Swedish winter wheat, spring barley and oats models on SCB `SkordarL2` yields and SMHI weather.
- Adds ERA5-Land soil moisture, a training-standardised SPEI-3 water-balance index, crop-calendar flowering heat and dry-spell windows, and SoilGrids clay and organic carbon.
- Adds Swedish winter rape, table potatoes and sugar beet only in counties where SCB records cultivation.
- Fits XGBoost quantile models at the 10th, 50th and 90th percentiles for tail shocks.
- Adds Statistics Denmark regional yields and DMI quality-controlled daily weather.
- Keeps strict out-of-time validation. Sweden: train ≤ 2004, test 2005–2025. Denmark: train ≤ 2016, test 2017–2025, because regional Danish harvests begin in 2006.

Streamlit and the CSRD/TCFD financial layer are not included.

## Data provenance

| Item | Source |
|---|---|
| Swedish yields | [SCB SkordarL2](https://api.scb.se/OV0104/v1/doris/en/ssd/START/JO/JO0601/SkordarL2). Crops: winter wheat `10`, spring barley `45`, oats `50`, table potatoes `150`, sugar beet `170`, winter rape `180` |
| Swedish weather | [SMHI metobs](https://opendata-download-metobs.smhi.se/api/version/1.0.json) parameters 22, 23, 2 and 5 |
| Swedish weather gap fill | ERA5 / ERA5-Land via [Open-Meteo archive](https://archive-api.open-meteo.com/v1/archive), only where station history is thin |
| Soil moisture | ERA5-Land daily volumetric soil water, 0–7 cm and 7–28 cm, Open-Meteo archive |
| Soil context | [ISRIC SoilGrids 2.0](https://rest.isric.org/soilgrids/v2.0/properties/query) clay, sand, silt and SOC, 0–15 cm. Citation: Poggio et al. 2021, *SOIL*, https://doi.org/10.5194/soil-7-217-2021. LUCAS topsoil files require ESDAC registration and were not downloaded |
| Danish yields | Statistics Denmark StatBank [HST77](https://api.statbank.dk/v1/tableinfo/HST77) 2006–2024, [HST88](https://api.statbank.dk/v1/tableinfo/HST88) 2025 cereals and rapeseed, [GROV88](https://api.statbank.dk/v1/tableinfo/GROV88) 2025 potatoes and sugar beet |
| Danish weather | [DMI climateData stationValue](https://opendataapi.dmi.dk/v2/climateData/collections/stationValue/items) daily `mean_temp` and `acc_precip` |
| 2050s climate | [SMHI Climate Change Scenario Tool](https://www.smhi.se/en/climate/tools-and-inspiration/climate-change-scenario/climate-change-scenario-tool) RCP4.5 and RCP8.5, Sweden only |

Units: yield `kg/ha`, temperature `°C`, precipitation `mm`, soil moisture `m³/m³`. Danish yields are published in `hkg/ha` and converted by multiplying by 100.

### Swedish county harmonization

Sweden’s 21 modern counties remain the modelling geography.

- Through 1996, Skåne is the production-weighted merge of former Kristianstad and Malmöhus.
- Through 1997, Västra Götaland is the production-weighted merge of former Göteborg och Bohus, Älvsborg and Skaraborg.
- Official missing values stay missing. Crops are never imputed into counties with no SCB harvest.
- The original three-cereal harmonized file still has 3,264 county × crop × year yields and a 3,257-row model frame.
- Extra SCB crops add 1,605 official county-year yields. Modelling keeps a county-crop series only when at least 8 official years exist. Sugar beet is modelled in Blekinge, Gotland, Halland, Kalmar and Skåne. Winter rape is modelled in 13 counties. Table potatoes appear in all 21 counties in the official series, but several northern and inland series end before 2005.

Starch potatoes (`160`) are a separate SCB crop and are not mixed into the table-potato series.

### Danish geography and coverage

The Danish model uses the eight non-overlapping agricultural areas in HST77/HST88/GROV88: Copenhagen/North Zealand, Bornholm, Region Sjælland, Funen, South Jutland, East Jutland, West Jutland and North Jutland. Parent regions that are split into provinces are not modelled a second time.

Coverage differences versus Sweden:

- Regional Danish harvests start in 2006. There is no official regional series for 1965–2005 in the current StatBank tables.
- HST77 oats are “Oats, mixed grains and other grains”. HST88 2025 oats are “Oats”.
- HST77 winter rape ends in 2014. Later tables publish rapeseed total only, so Denmark is modelled on rapeseed total.
- HST88 lists 2026, but regional 2026 yields were `..` at fetch time and are excluded.
- Sugar beet is kept only where DST reports positive area or production. Zero area and zero production are treated as no cultivation, including years when DST printed a zero yield.
- DMI daily climate data are quality-controlled. Eight region-days on 2005-01-01 were missing and were left missing; they fall outside the modelled growing seasons.
- No Danish official 2050 county/region RCP ensemble equivalent to the SMHI tool was retrieved, so 2050s scenarios remain Sweden-only.

## Methods

### Growing seasons and flowering windows

Calendar windows are crop calendars, not field-observed phenology.

- Winter wheat and winter rape: autumn Sep–Nov of `t-1`, winter Dec `t-1`–Feb `t`, spring/summer from March of `t`.
- Spring barley and oats: Apr–Aug of `t`.
- Table potatoes: May–Sep of `t`.
- Sugar beet: Apr–Oct of `t`.
- Flowering / mid-season stress windows: winter rape May; winter wheat June; spring barley 20 Jun–20 Jul; oats 25 Jun–25 Jul; potatoes July; sugar beet July–August.

### Drought features

- ERA5-Land 7–28 cm soil moisture averaged over the flowering window and the growing season.
- SPEI-3 computed as a Thornthwaite precipitation-minus-PET water-balance z-score, standardised on the training period. This is a documented SPEI-style index, not the Vicente-Serrano log-logistic SPEI.
- Flowering heat days (daily mean > 20 °C), flowering dry-spell length, and flowering mean temperature.
- SoilGrids clay and SOC as static county or region context.

Climate anomalies are measured against each county’s or region’s training-period climate.

### Quantile intervals

XGBoost quantile regression is fit on the yield anomaly at α = 0.1, 0.5 and 0.9. The training-only trend is added back. The 80% interval is the ordered pair of the 10th and 90th percentile predictions.

## Original Swedish results, reproduced

The original three-cereal pipeline was rerun on current `main` inputs and matched the previous published MAE values. Those files are kept as `outputs/sweden_original_*`.

| Crop | County mean | Last-5 MA | Linear trend | Ridge | Random Forest | XGBoost | XGB MAE % | XGB anomaly R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Winter wheat | 1,496 | 1,033 | 1,055 | 926 | **881** | 886 | 14.8% | −0.17 |
| Spring barley | 837 | 663 | 919 | 612 | **599** | 606 | 15.8% | −0.01 |
| Oats | 741 | 620 | 780 | 608 | **598** | 618 | 16.5% | 0.08 |

Original 2018 XGBoost MAE: winter wheat 1,188, spring barley 854, oats 968 kg/ha. Winter wheat stayed close to the last-five-year baseline.

The original 2050s climate-only SMHI scenarios are unchanged: winter wheat +5.7% RCP4.5 and +7.0% RCP8.5; spring barley −3.9% in both scenarios; oats −5.3% RCP4.5 and −5.6% RCP8.5.

## Upgraded Swedish out-of-time results, 2005–2025

MAE and RMSE are kg/ha. The upgraded three-cereal models use the new drought, soil and flowering features. One spring-barley training row and one oats training row drop relative to the original frame because the extra seasonal windows are incomplete.

| Crop | Last-5 MA | XGBoost MAE | XGBoost RMSE | XGB MAE % | n |
|---|---:|---:|---:|---:|---:|
| Winter wheat | 1,033 | 878 | 1,054 | 14.7% | 320 |
| Spring barley | 663 | 567 | 724 | 14.8% | 441 |
| Oats | 620 | 559 | 707 | 15.0% | 360 |
| Winter rape | 651 | 530 | 662 | 17.1% | 226 |
| Table potatoes | 4,563 | 4,328 | 5,324 | 15.7% | 217 |
| Sugar beet | 12,507 | 10,885 | 13,825 | 18.3% | 78 |

On the three cereals, the upgraded XGBoost MAE is lower than the original XGBoost MAE. Winter rape XGBoost beats last-5, but the linear-trend baseline is lower still (479 kg/ha). Table-potato XGBoost beats last-5, but the county-mean baseline is lower (3,727 kg/ha). Sugar-beet XGBoost is essentially tied with the linear trend (10,899 kg/ha).

## Denmark out-of-time results, 2017–2025

| Crop | Last-5 MA | Linear trend | XGBoost MAE | XGBoost RMSE | XGB MAE % | n |
|---|---:|---:|---:|---:|---:|---:|
| Winter wheat | 777 | **729** | 789 | 926 | 10.1% | 72 |
| Spring barley | 843 | 1,078 | **756** | 1,016 | 13.3% | 72 |
| Oats, mixed grains | 747 | 905 | **707** | 893 | 14.5% | 72 |
| Rapeseed total | 409 | **367** | 375 | 471 | 9.3% | 72 |
| Potatoes for consumption | 7,464 | **7,230** | 7,759 | 10,024 | 21.0% | 72 |
| Sugar beet | 14,728 | **12,610** | 16,911 | 18,602 | 22.5% | 18 |

XGBoost beats last-5 for Danish spring barley, oats and rapeseed. It does not beat last-5 for winter wheat, potatoes or sugar beet. Linear trend is the strongest simple baseline for several Danish crops. The Danish sugar-beet test set has only 18 rows, mostly Funen and Sjælland after 2016.

## 2018 drought backtest

The upgraded drought features and quantile models are compared with the original Swedish backtest. Improvement is reported even where it is incomplete.

| Crop | Original XGB MAE | Upgraded XGB MAE | Upgraded Q10 MAE | 80% interval coverage in 2018 |
|---|---:|---:|---:|---:|
| Winter wheat | 1,188 | 915 | 681 | 0.20 |
| Spring barley | 854 | 726 | 689 | 0.43 |
| Oats | 968 | 772 | 615 | 0.40 |

The upgraded mean model moves 2018 winter wheat from 5,361 to 4,998 kg/ha against an actual mean of 4,199. That is a real improvement over the original miss, and the lower quantile is closer still, but the 80% interval covers only 20% of winter-wheat counties. Across the full 2005–2025 Swedish test set, 80% coverage is 0.25 for winter wheat, 0.42 for spring barley and 0.52 for oats. The intervals are too narrow and are not yet calibrated tail probabilities.

Denmark 2018 XGBoost MAE: winter wheat 1,391, spring barley 1,644, oats 1,215, rapeseed 454, potatoes 10,744, sugar beet 5,527 kg/ha. For the Danish cereals, every 2018 observation fell below the model’s 10th percentile, so the interval also failed as a drought envelope.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/fetch_real_data.py
python scripts/pipeline.py
python scripts/make_case_study.py
```

`fetch_real_data.py` caches official downloads under `data/real/` and `data/real/denmark/`. The pipeline first reproduces the original Swedish models, then writes the upgraded Nordic metrics. Chrome or Chromium prints the case study to PDF.

## Limitations

- County and region weather is a spatial average, not a field observation.
- Early SCB standard errors are often unpublished.
- Flowering windows are fixed calendars.
- SPEI-3 here is a Thornthwaite z-score, not a fitted log-logistic SPEI.
- SoilGrids values are point samples around centroids, not cadastral soil maps.
- Quantile intervals under-cover the nominal 80% level.
- Danish regional history is short, crop definitions change across tables, and HST77 area is published in 1,000 ha.
- The models do not represent irrigation, variety change or other adaptation.
- 2050s results remain Swedish climate-only statistical scenarios from the original models.

## License

Code: MIT. Figures and case study: CC BY 4.0.
