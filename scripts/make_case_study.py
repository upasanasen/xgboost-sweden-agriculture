"""Build the 1-page visual case study from pipeline outputs."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "figures"

CROP_LABEL = {
    "winter_wheat": "Winter wheat",
    "spring_barley": "Spring barley",
    "oats": "Oats",
    "winter_rape": "Winter rape",
    "rape_total": "Rapeseed total",
    "potatoes": "Potatoes",
    "sugar_beet": "Sugar beet",
}


def fmt(x, digits=0):
    if pd.isna(x):
        return "—"
    if digits == 0:
        return f"{x:,.0f}"
    return f"{x:,.{digits}f}"


def metric(comparison, country, crop, model, col):
    row = comparison[
        (comparison.country == country) & (comparison.crop == crop) & (comparison.model == model)
    ]
    if row.empty:
        return float("nan")
    return float(row[col].iloc[0])


def main() -> None:
    comparison = pd.read_csv(OUT / "model_comparison.csv")
    drought = pd.read_csv(OUT / "drought_2018_summary.csv")
    ablation = pd.read_csv(OUT / "drought_2018_ablation.csv")
    intervals = pd.read_csv(OUT / "quantile_interval_coverage.csv")
    original = pd.read_csv(OUT / "sweden_original_model_comparison.csv")
    headline = json.loads((OUT / "headline_metrics.json").read_text())
    provenance = json.loads((ROOT / "data" / "real" / "provenance.json").read_text())
    ext = json.loads((ROOT / "data" / "real" / "provenance_extensions.json").read_text())

    se_rows = []
    for crop in ["winter_wheat", "spring_barley", "oats", "winter_rape", "potatoes", "sugar_beet"]:
        if comparison[(comparison.country == "Sweden") & (comparison.crop == crop)].empty:
            continue
        se_rows.append(
            "<tr>"
            f"<td>{CROP_LABEL[crop]}</td>"
            f"<td>{fmt(metric(comparison, 'Sweden', crop, 'last5_ma', 'mae_kg_ha'))}</td>"
            f"<td>{fmt(metric(comparison, 'Sweden', crop, 'xgboost', 'mae_kg_ha'))}</td>"
            f"<td>{fmt(metric(comparison, 'Sweden', crop, 'xgboost', 'rmse_kg_ha'))}</td>"
            f"<td>{fmt(metric(comparison, 'Sweden', crop, 'xgboost', 'mae_pct_mean'), 1)}%</td>"
            "</tr>"
        )

    dk_rows = []
    for crop in ["winter_wheat", "spring_barley", "oats", "rape_total", "potatoes", "sugar_beet"]:
        if comparison[(comparison.country == "Denmark") & (comparison.crop == crop)].empty:
            continue
        dk_rows.append(
            "<tr>"
            f"<td>{CROP_LABEL[crop]}</td>"
            f"<td>{fmt(metric(comparison, 'Denmark', crop, 'last5_ma', 'mae_kg_ha'))}</td>"
            f"<td>{fmt(metric(comparison, 'Denmark', crop, 'xgboost', 'mae_kg_ha'))}</td>"
            f"<td>{fmt(metric(comparison, 'Denmark', crop, 'xgboost', 'rmse_kg_ha'))}</td>"
            f"<td>{fmt(metric(comparison, 'Denmark', crop, 'xgboost', 'mae_pct_mean'), 1)}%</td>"
            "</tr>"
        )

    drought_html = []
    se_d = drought[drought.country == "Sweden"]
    for rec in se_d.itertuples(index=False):
        drought_html.append(
            "<tr>"
            f"<td>{CROP_LABEL.get(rec.crop, rec.crop)}</td>"
            f"<td>{fmt(rec.actual_mean)}</td>"
            f"<td>{fmt(rec.xgb_mean)}</td>"
            f"<td>{fmt(rec.q10_mean)}</td>"
            f"<td>{fmt(rec.last5_mean)}</td>"
            f"<td>{fmt(rec.xgb_mae)}</td>"
            f"<td>{fmt(rec.coverage_80, 2)}</td>"
            "</tr>"
        )

    abl_html = []
    for rec in ablation.itertuples(index=False):
        improved = "yes" if rec.drought_features_improved_mae else "no"
        abl_html.append(
            "<tr>"
            f"<td>{CROP_LABEL[rec.crop]}</td>"
            f"<td>{fmt(rec.original_xgb_mae)}</td>"
            f"<td>{fmt(rec.upgraded_xgb_mae)}</td>"
            f"<td>{fmt(rec.upgraded_q10_mae)}</td>"
            f"<td>{improved}</td>"
            "</tr>"
        )

    orig_bits = []
    for crop in ["winter_wheat", "spring_barley", "oats"]:
        row = original[(original.crop == crop) & (original.model == "xgboost")]
        if not row.empty:
            orig_bits.append(f"{CROP_LABEL[crop]} {fmt(float(row.mae_kg_ha.iloc[0]))}")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Nordic crop yields: Sweden and Denmark case study</title>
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
    h1 {{ font-size: 17px; margin: 0; color: #14532d; }}
    .sub {{ font-size: 10px; color: #44403c; margin-top: 2px; }}
    .meta {{ font-size: 9.5px; text-align: right; color: #57534e; }}
    h2 {{ font-size: 11px; margin: 0 0 3px; color: #14532d; }}
    p, li {{ font-size: 9.2px; line-height: 1.28; margin: 0 0 3px; }}
    .grid {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 8px; }}
    .card {{ border: 1px solid #d6d3d1; border-radius: 6px; padding: 7px 8px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 8.4px; }}
    th, td {{ border-bottom: 1px solid #e7e5e4; padding: 2px 4px; text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: #44403c; font-weight: 600; }}
    img {{ width: 100%; height: 42mm; object-fit: contain; display: block; background: #fff; }}
    .figs {{ display: grid; grid-template-columns: 1.1fr 1fr 0.95fr; gap: 6px; margin-top: 6px; }}
    .caption {{ font-size: 8.1px; color: #57534e; margin-top: 1px; }}
    footer {{ margin-top: 4px; font-size: 7.6px; color: #57534e; line-height: 1.25; }}
  </style>
</head>
<body>
  <div class="page">
    <header>
      <div>
        <h1>Nordic crop yields from official statistics and weather</h1>
        <div class="sub">Sweden SCB + SMHI, Denmark DST + DMI · drought features, quantile intervals, extra crops · Upasana Sen</div>
      </div>
      <div class="meta">
        Official data only<br/>
        Sweden train ≤ 2004 · test 2005–2025<br/>
        Denmark train ≤ 2016 · test 2017–2025
      </div>
    </header>

    <div class="grid">
      <div class="card">
        <h2>Executive summary</h2>
        <p>
          The original Swedish three-cereal models remain reproducible
          (XGBoost MAE kg/ha: {'; '.join(orig_bits)}). The upgrade adds ERA5-Land
          soil moisture, a training-standardised SPEI-3 water-balance index,
          crop-calendar flowering heat and dry-spell windows, SoilGrids clay and
          organic carbon, and SCB winter rape, table potatoes and sugar beet
          only where those crops are recorded.
        </p>
        <p>
          Denmark uses Statistics Denmark HST77/HST88/GROV88 regional yields and
          DMI quality-controlled daily weather. Regional Danish harvests begin in
          2006, so the out-of-time split is train ≤ 2016, test 2017–2025.
          Quantile models give 10th–90th percentile intervals for tail shocks.
        </p>
      </div>
      <div class="card">
        <h2>Sweden out-of-time MAE, 2005–2025 (kg/ha)</h2>
        <table>
          <thead>
            <tr><th>Crop</th><th>Last-5 MA</th><th>XGBoost</th><th>RMSE</th><th>MAE % of mean</th></tr>
          </thead>
          <tbody>
            {''.join(se_rows)}
          </tbody>
        </table>
        <p class="caption">All figures are computed from <code>outputs/model_comparison.csv</code> after the pipeline run.</p>
      </div>
    </div>

    <div class="figs">
      <div>
        <img src="figures/drought_2018_upgrade.png" alt="2018 drought upgrade"/>
        <div class="caption">2018: actual vs upgraded XGBoost vs lower quantile. Ablation vs the original models is in the table below.</div>
      </div>
      <div>
        <img src="figures/nordic_model_comparison.png" alt="Nordic MAE"/>
        <div class="caption">Upgraded XGBoost MAE as a percent of each crop’s test-period mean yield, so cereals and root crops can be compared.</div>
      </div>
      <div>
        <img src="figures/shap_summary.png" alt="SHAP"/>
        <div class="caption">Original three-cereal SHAP summary from the reproduced baseline models. Upgraded SHAP values are in shap_importance.csv.</div>
      </div>
    </div>

    <div class="grid" style="margin-top:6px;">
      <div class="card">
        <h2>2018 drought backtest, Sweden</h2>
        <table>
          <thead>
            <tr><th>Crop</th><th>Actual</th><th>XGB</th><th>Q10</th><th>Last-5</th><th>XGB MAE</th><th>80% cover</th></tr>
          </thead>
          <tbody>
            {''.join(drought_html)}
          </tbody>
        </table>
      </div>
      <div class="card">
        <h2>Did drought features improve 2018?</h2>
        <table>
          <thead>
            <tr><th>Crop</th><th>Original XGB MAE</th><th>Upgrade MAE</th><th>Q10 MAE</th><th>MAE improved?</th></tr>
          </thead>
          <tbody>
            {''.join(abl_html)}
          </tbody>
        </table>
        <p class="caption">Improvement is reported from the actual backtest, including cases where the upgrade does not help.</p>
      </div>
    </div>

    <div class="grid" style="margin-top:6px;">
      <div class="card">
        <h2>Denmark out-of-time MAE, 2017–2025 (kg/ha)</h2>
        <table>
          <thead>
            <tr><th>Crop</th><th>Last-5 MA</th><th>XGBoost</th><th>RMSE</th><th>MAE % of mean</th></tr>
          </thead>
          <tbody>
            {''.join(dk_rows)}
          </tbody>
        </table>
      </div>
      <div class="card">
        <h2>Coverage, sources, limitations</h2>
        <p>
          Sweden yields: SCB SkordarL2. Weather: SMHI, ERA5-Land only for documented gaps.
          Soil moisture: ERA5-Land. Soil: SoilGrids 2.0. Denmark yields: DST, hkg/ha × 100.
          Denmark weather: DMI climateData daily mean temperature and precipitation.
          HST77 oats include mixed grains; winter rape ends in 2014, so Denmark uses rapeseed total.
          Regional HST88 2026 values were unpublished at fetch time. County/region averages,
          no irrigation or variety effects, 2050s scenarios remain Sweden-only SMHI RCP runs
          from the original models.
        </p>
      </div>
    </div>
    <footer>
      Sources: {provenance.get("yield_source")} · SMHI · {ext["soil_moisture"]["source"]} · SoilGrids · DST StatBank · DMI climateData.
      Reproduce: pip install -r requirements.txt; python scripts/fetch_real_data.py; python scripts/pipeline.py; python scripts/make_case_study.py.
    </footer>
  </div>
</body>
</html>
"""
    (OUT / "case_study.html").write_text(html, encoding="utf-8")
    print(f"wrote {OUT / 'case_study.html'}")
    pdf = OUT / "case_study.pdf"
    chrome = Path("/usr/bin/google-chrome")
    if chrome.exists():
        subprocess.run(
            [
                str(chrome), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", (OUT / "case_study.html").resolve().as_uri(),
            ],
            check=False,
        )
        print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
