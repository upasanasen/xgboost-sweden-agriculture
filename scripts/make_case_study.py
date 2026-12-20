"""Build the 1-page visual case study from pipeline outputs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "figures"

CROP_LABEL = {
    "winter_wheat": "Winter wheat",
    "spring_barley": "Spring barley",
    "oats": "Oats",
}


def fmt(x, digits=0):
    if pd.isna(x):
        return "—"
    if digits == 0:
        return f"{x:,.0f}"
    return f"{x:,.{digits}f}"


def main() -> None:
    comparison = pd.read_csv(OUT / "model_comparison.csv")
    drought = pd.read_csv(OUT / "drought_2018_summary.csv")
    forecast = pd.read_csv(OUT / "forecast_2050_summary.csv")
    shap = pd.read_csv(OUT / "shap_importance.csv")
    headline = json.loads((OUT / "headline_metrics.json").read_text())
    provenance = json.loads((ROOT / "data" / "real" / "provenance.json").read_text())
    coverage = pd.read_csv(ROOT / "data" / "real" / "crop_county_coverage.csv")

    def metric(crop, model, col):
        row = comparison[(comparison.crop == crop) & (comparison.model == model)]
        return float(row[col].iloc[0])

    rows_html = []
    for crop in ["winter_wheat", "spring_barley", "oats"]:
        rows_html.append(
            "<tr>"
            f"<td>{CROP_LABEL[crop]}</td>"
            f"<td>{fmt(metric(crop, 'county_mean', 'mae_kg_ha'))}</td>"
            f"<td>{fmt(metric(crop, 'last5_ma', 'mae_kg_ha'))}</td>"
            f"<td>{fmt(metric(crop, 'linear_trend', 'mae_kg_ha'))}</td>"
            f"<td>{fmt(metric(crop, 'ridge', 'mae_kg_ha'))}</td>"
            f"<td>{fmt(metric(crop, 'random_forest', 'mae_kg_ha'))}</td>"
            f"<td><strong>{fmt(metric(crop, 'xgboost', 'mae_kg_ha'))}</strong></td>"
            f"<td>{fmt(metric(crop, 'xgboost', 'mae_pct_mean'), 1)}%</td>"
            f"<td>{fmt(metric(crop, 'xgboost', 'anomaly_r2'), 2)}</td>"
            "</tr>"
        )

    drought_html = []
    for rec in drought.itertuples(index=False):
        drought_html.append(
            "<tr>"
            f"<td>{CROP_LABEL[rec.crop]}</td>"
            f"<td>{fmt(rec.actual_mean)}</td>"
            f"<td>{fmt(rec.xgb_mean)}</td>"
            f"<td>{fmt(rec.last5_mean)}</td>"
            f"<td>{fmt(rec.xgb_mae)}</td>"
            f"<td>{fmt(rec.last5_mae)}</td>"
            "</tr>"
        )

    fc_html = []
    for rec in forecast.itertuples(index=False):
        fc_html.append(
            "<tr>"
            f"<td>{CROP_LABEL[rec.crop]}</td>"
            f"<td>{rec.scenario}</td>"
            f"<td>{int(rec.n_counties)}</td>"
            f"<td>{fmt(rec.baseline_2015_2024_kg_ha)}</td>"
            f"<td>{fmt(rec.climate_only_2050_kg_ha)}</td>"
            f"<td>{rec.climate_only_pct:+.1f}%</td>"
            f"<td>{rec.ensemble_low_pct:+.1f}% to {rec.ensemble_high_pct:+.1f}%</td>"
            "</tr>"
        )

    shap_bits = []
    for crop in ["winter_wheat", "spring_barley", "oats"]:
        top = shap[shap.crop == crop].head(3)
        names = ", ".join(top["feature"].tolist())
        shap_bits.append(f"<strong>{CROP_LABEL[crop]}:</strong> {names}")

    n_ww = coverage[coverage.crop == "winter_wheat"].county.nunique()
    n_sb = coverage[coverage.crop == "spring_barley"].county.nunique()
    n_oa = coverage[coverage.crop == "oats"].county.nunique()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Swedish cereal yields: real-data forecast case study</title>
  <style>
    @page {{ size: A4 landscape; margin: 7mm; }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: "Liberation Sans", Arial, sans-serif;
      color: #1c1917; background: white;
    }}
    .page {{
      width: 283mm; height: 196mm; padding: 0; overflow: hidden;
    }}
    header {{
      display: flex; justify-content: space-between; align-items: flex-end;
      border-bottom: 3px solid #1f6f4a; padding-bottom: 6px; margin-bottom: 8px;
    }}
    h1 {{ font-size: 18px; margin: 0; color: #14532d; }}
    .sub {{ font-size: 10px; color: #44403c; margin-top: 2px; }}
    .meta {{ font-size: 9.5px; text-align: right; color: #57534e; }}
    h2 {{ font-size: 11px; margin: 0 0 3px; color: #14532d; }}
    p, li {{ font-size: 9.4px; line-height: 1.28; margin: 0 0 3px; }}
    .grid {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 8px; }}
    .card {{ border: 1px solid #d6d3d1; border-radius: 6px; padding: 7px 8px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 8.6px; }}
    th, td {{ border-bottom: 1px solid #e7e5e4; padding: 2px 4px; text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: #44403c; font-weight: 600; }}
    img {{ width: 100%; height: 48mm; object-fit: contain; display: block; background: #fff; }}
    .figs {{ display: grid; grid-template-columns: 1.15fr 1fr 0.95fr; gap: 6px; margin-top: 6px; }}
    .caption {{ font-size: 8.2px; color: #57534e; margin-top: 1px; }}
    footer {{ margin-top: 4px; font-size: 8px; color: #57534e; }}
  </style>
</head>
<body>
  <div class="page">
    <header>
      <div>
        <h1>Forecasting Swedish cereal yields from official data</h1>
        <div class="sub">County hectare yields for winter wheat, spring barley and oats, 1965–2025 · Upasana Sen</div>
      </div>
      <div class="meta">
        Real SCB + SMHI data only<br/>
        Train ≤ 2004 · Test 2005–2025<br/>
        Out-of-time validation
      </div>
    </header>

    <div class="grid">
      <div class="card">
        <h2>Executive summary</h2>
        <p>
          Official SCB JO0601 yields and SMHI weather, 1965–2025. Only recorded county × crop
          pairs are modelled (winter wheat {n_ww} counties, spring barley {n_sb}, oats {n_oa}).
          Kristianstad + Malmöhus → Skåne and the three western predecessor län → Västra Götaland
          are production-weighted.
        </p>
        <p>
          Train ≤ 2004, test 2005–2025. Predictions start from the county last-five-year mean,
          then weather adjusts for May–July rain, heat, dry spells and GDD. 2018 is the drought check.
          2050s figures are climate-only vs 2015–2024, using SMHI RCP4.5 and RCP8.5 county ensembles.
        </p>
      </div>
      <div class="card">
        <h2>Out-of-time test MAE, 2005–2025 (kg/ha)</h2>
        <table>
          <thead>
            <tr>
              <th>Crop</th><th>County mean</th><th>Last-5 MA</th><th>Linear trend</th>
              <th>Ridge</th><th>RF</th><th>XGBoost</th><th>XGB % of mean</th><th>Anom. R²</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows_html)}
          </tbody>
        </table>
        <p class="caption">All figures are computed from <code>outputs/model_comparison.csv</code> after the real-data pipeline run. MAE % uses the crop’s 2005–2025 mean yield.</p>
      </div>
    </div>

    <div class="figs">
      <div>
        <img src="figures/drought_2018_compact.png" alt="2018 drought backtest"/>
        <div class="caption">2018 drought: actual vs XGBoost vs last-5 baseline. County detail: figures/drought_2018_backtest.png.</div>
      </div>
      <div>
        <img src="figures/shap_summary.png" alt="SHAP climate drivers"/>
        <div class="caption">SHAP: May–July rain leads spring barley and oats; winter temperature and GDD lead winter wheat.</div>
      </div>
      <div>
        <img src="figures/forecast_2050.png" alt="2050 climate-only forecast"/>
        <div class="caption">Climate-only 2050s change vs 2015–2024, with SMHI ensemble range.</div>
      </div>
    </div>

    <div class="grid" style="margin-top:6px;">
      <div class="card">
        <h2>2018 drought backtest</h2>
        <table>
          <thead>
            <tr><th>Crop</th><th>Actual mean</th><th>XGB mean</th><th>Last-5 mean</th><th>XGB MAE</th><th>Last-5 MAE</th></tr>
          </thead>
          <tbody>
            {''.join(drought_html)}
          </tbody>
        </table>
      </div>
      <div class="card">
        <h2>2050s climate-only forecast</h2>
        <table>
          <thead>
            <tr><th>Crop</th><th>Scenario</th><th>Counties</th><th>2015–24</th><th>2050s</th><th>Change</th><th>Ensemble range</th></tr>
          </thead>
          <tbody>
            {''.join(fc_html)}
          </tbody>
        </table>
      </div>
    </div>

    <div class="card" style="margin-top:6px;">
      <h2>Methodology, sources, limitations</h2>
      <p>
        Yields: SCB SkordarL2 / JO0601, kg/ha. Climate: SMHI parameters 22/23/2/5, county-aggregated,
        ERA5-Land only for documented gaps. Winter wheat season: Sep(t−1)–Aug(t); spring crops Apr–Aug(t).
        Scenarios: SMHI RCP4.5/RCP8.5 county ensembles, 2041–2070.
        Limitations: county averages, unpublished early standard errors, no adaptation or irrigation,
        2018 winter-wheat losses exceeded the 1965–2004 training drought response, forecasts only where crops are grown.
      </p>
    </div>
    <footer>
      Sources: {provenance.get("yield_source")} · SMHI open data · SMHI scenario tool.
      Reproducible run: <code>pip install -r requirements.txt && python scripts/fetch_real_data.py && python scripts/pipeline.py && python scripts/make_case_study.py</code>.
    </footer>
  </div>
</body>
</html>
"""
    (OUT / "case_study.html").write_text(html, encoding="utf-8")
    print(f"wrote {OUT / 'case_study.html'}")


if __name__ == "__main__":
    main()
