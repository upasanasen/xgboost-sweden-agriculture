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


def fin_row(summary, country, crop):
    row = summary[(summary.country == country) & (summary.crop == crop)]
    if row.empty:
        return None
    return row.iloc[0]


def main() -> None:
    comparison = pd.read_csv(OUT / "model_comparison.csv")
    drought = pd.read_csv(OUT / "drought_2018_summary.csv")
    ablation = pd.read_csv(OUT / "drought_2018_ablation.csv")
    original = pd.read_csv(OUT / "sweden_original_model_comparison.csv")
    provenance = json.loads((ROOT / "data" / "real" / "provenance.json").read_text())
    ext = json.loads((ROOT / "data" / "real" / "provenance_extensions.json").read_text())
    prices = pd.read_csv(OUT / "financial_prices_used.csv")
    fin_2018 = pd.read_csv(OUT / "revenue_at_risk_2018_summary.csv")
    fin_2050 = pd.read_csv(OUT / "revenue_at_risk_2050_summary.csv")

    se_rows = []
    for crop in ["winter_wheat", "spring_barley", "oats", "winter_rape", "potatoes", "sugar_beet"]:
        if comparison[(comparison.country == "Sweden") & (comparison.crop == crop)].empty:
            continue
        se_rows.append(
            "<tr>"
            f"<td>{CROP_LABEL[crop]}</td>"
            f"<td>{fmt(metric(comparison, 'Sweden', crop, 'last5_ma', 'mae_kg_ha'))}</td>"
            f"<td>{fmt(metric(comparison, 'Sweden', crop, 'xgboost', 'mae_kg_ha'))}</td>"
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
            f"<td>{improved}</td>"
            "</tr>"
        )

    fin_html = []
    for country, crop in [
        ("Sweden", "winter_wheat"),
        ("Sweden", "spring_barley"),
        ("Sweden", "oats"),
        ("Denmark", "winter_wheat"),
        ("Denmark", "spring_barley"),
        ("Denmark", "oats"),
    ]:
        rec = fin_row(fin_2018, country, crop)
        if rec is None:
            continue
        unit = rec.currency
        fin_html.append(
            "<tr>"
            f"<td>{country[:2]} {CROP_LABEL[crop]}</td>"
            f"<td>{fmt(rec.price_per_100kg, 2)} {unit}/100 kg</td>"
            f"<td>{fmt(rec.actual_revenue_at_risk_per_ha_local_mean)} {unit}/ha</td>"
            f"<td>{fmt(rec.actual_revenue_at_risk_per_ha_eur_mean)} EUR/ha</td>"
            f"<td>{fmt(rec.actual_portfolio_revenue_at_risk_local / 1e6, 1)} m {unit}</td>"
            "</tr>"
        )

    scen_html = []
    for rec in fin_2050.itertuples(index=False):
        scen_html.append(
            "<tr>"
            f"<td>{CROP_LABEL[rec.crop]} {rec.scenario}</td>"
            f"<td>{fmt(rec.yield_shock_kg_ha_mean)}</td>"
            f"<td>{fmt(rec.revenue_change_per_ha_sek_mean)} SEK/ha</td>"
            f"<td>{fmt(rec.revenue_at_risk_per_ha_sek_mean)} SEK/ha</td>"
            f"<td>{fmt(rec.portfolio_revenue_change_sek / 1e6, 1)} m SEK</td>"
            "</tr>"
        )

    orig_bits = []
    for crop in ["winter_wheat", "spring_barley", "oats"]:
        row = original[(original.crop == crop) & (original.model == "xgboost")]
        if not row.empty:
            orig_bits.append(f"{CROP_LABEL[crop]} {fmt(float(row.mae_kg_ha.iloc[0]))}")

    se_wheat_price = prices[(prices.country == "Sweden") & (prices.crop == "winter_wheat") & (prices.year == 2018)].iloc[0]
    dk_wheat_price = prices[(prices.country == "Denmark") & (prices.crop == "winter_wheat") & (prices.year == 2018)].iloc[0]
    se_wheat_2025 = prices[(prices.country == "Sweden") & (prices.crop == "winter_wheat") & (prices.year == 2025)].iloc[0]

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
    h1 {{ font-size: 16px; margin: 0; color: #14532d; }}
    .sub {{ font-size: 9.5px; color: #44403c; margin-top: 2px; }}
    .meta {{ font-size: 9px; text-align: right; color: #57534e; }}
    h2 {{ font-size: 10.5px; margin: 0 0 3px; color: #14532d; }}
    p, li {{ font-size: 8.7px; line-height: 1.26; margin: 0 0 3px; }}
    .grid {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 8px; }}
    .grid3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }}
    .card {{ border: 1px solid #d6d3d1; border-radius: 6px; padding: 6px 7px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 8px; }}
    th, td {{ border-bottom: 1px solid #e7e5e4; padding: 1.5px 3px; text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: #44403c; font-weight: 600; }}
    img {{ width: 100%; height: 34mm; object-fit: contain; display: block; background: #fff; }}
    .figs {{ display: grid; grid-template-columns: 1.05fr 1fr 0.95fr; gap: 6px; margin-top: 6px; }}
    .caption {{ font-size: 7.7px; color: #57534e; margin-top: 1px; }}
    footer {{ margin-top: 4px; font-size: 7.3px; color: #57534e; line-height: 1.25; }}
  </style>
</head>
<body>
  <div class="page">
    <header>
      <div>
        <h1>Nordic crop yields, drought risk, and revenue-at-risk</h1>
        <div class="sub">Sweden SCB + SMHI, Denmark DST + DMI · drought features, quantile intervals, CSRD/TCFD financial layer · Upasana Sen</div>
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
          (XGBoost MAE kg/ha: {'; '.join(orig_bits)}). The upgrade adds drought
          features, extra SCB crops, quantile intervals and a Denmark benchmark.
          Yield shocks are then valued with official settlement prices:
          Jordbruksverket JO1001 for Sweden and Statistics Denmark LPRIS31/LPRIS32
          for Denmark. 2018 winter wheat prices used here are
          {fmt(se_wheat_price.price_per_100kg, 2)} SEK/100 kg
          ({se_wheat_price["product"]}, {int(se_wheat_price["year"])}) and
          {fmt(dk_wheat_price.price_per_100kg, 2)} DKK/100 kg
          ({dk_wheat_price["product"]}, {int(dk_wheat_price["year"])}).
        </p>
        <p>
          2050s financial scenarios stay Sweden-only and use constant 2025 prices,
          including winter wheat at {fmt(se_wheat_2025.price_per_100kg, 2)} SEK/100 kg.
          No Danish 2050 regional RCP ensemble was retrieved. EUR figures use the
          Riksbank SEK/EUR daily mean and the Danmarks Nationalbank annual DKK/EUR rate.
        </p>
      </div>
      <div class="card">
        <h2>Sweden out-of-time MAE, 2005–2025 (kg/ha)</h2>
        <table>
          <thead>
            <tr><th>Crop</th><th>Last-5 MA</th><th>XGBoost</th><th>MAE % of mean</th></tr>
          </thead>
          <tbody>
            {''.join(se_rows)}
          </tbody>
        </table>
        <p class="caption">All figures are computed from committed pipeline outputs.</p>
      </div>
    </div>

    <div class="figs">
      <div>
        <img src="figures/drought_2018_upgrade.png" alt="2018 drought upgrade"/>
        <div class="caption">2018: actual vs upgraded XGBoost vs lower quantile.</div>
      </div>
      <div>
        <img src="figures/revenue_at_risk_2018_sweden.png" alt="2018 revenue at risk"/>
        <div class="caption">Sweden 2018 revenue-at-risk per hectare at official 2018 prices.</div>
      </div>
      <div>
        <img src="figures/revenue_change_2050_sweden.png" alt="2050 revenue change"/>
        <div class="caption">Sweden 2050s climate-only revenue change at constant 2025 prices.</div>
      </div>
    </div>

    <div class="grid3" style="margin-top:6px;">
      <div class="card">
        <h2>2018 drought backtest, Sweden</h2>
        <table>
          <thead>
            <tr><th>Crop</th><th>Actual</th><th>XGB MAE</th><th>80% cover</th></tr>
          </thead>
          <tbody>
            {''.join(drought_html)}
          </tbody>
        </table>
        <table style="margin-top:4px;">
          <thead>
            <tr><th>Crop</th><th>Original MAE</th><th>Upgrade MAE</th><th>Improved?</th></tr>
          </thead>
          <tbody>
            {''.join(abl_html)}
          </tbody>
        </table>
      </div>
      <div class="card">
        <h2>2018 realised revenue-at-risk</h2>
        <table>
          <thead>
            <tr><th>Crop</th><th>Price</th><th>RaR / ha</th><th>EUR / ha</th><th>Portfolio RaR</th></tr>
          </thead>
          <tbody>
            {''.join(fin_html)}
          </tbody>
        </table>
        <p class="caption">Shock = official 2018 yield minus last-five-year baseline. Portfolio uses official harvested area. Prices: JO1001 2018 and LPRIS31 2018.</p>
      </div>
      <div class="card">
        <h2>Sweden 2050s, constant 2025 prices</h2>
        <table>
          <thead>
            <tr><th>Crop / scenario</th><th>Yield shock</th><th>Revenue change</th><th>RaR / ha</th><th>Portfolio</th></tr>
          </thead>
          <tbody>
            {''.join(scen_html)}
          </tbody>
        </table>
        <p class="caption">Climate-only SMHI RCP scenarios for the original three cereals. Winter wheat yield rises on average; oats and spring barley fall. Denmark 2050 financial scenarios are omitted.</p>
      </div>
    </div>

    <div class="grid" style="margin-top:6px;">
      <div class="card">
        <h2>Denmark out-of-time MAE, 2017–2025 (kg/ha)</h2>
        <table>
          <thead>
            <tr><th>Crop</th><th>Last-5 MA</th><th>XGBoost</th><th>MAE % of mean</th></tr>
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
          Denmark yields: DST. Prices: Jordbruksverket JO1001; DST LPRIS31 (2018) and LPRIS32 (2025).
          FX: Riksbank SEKEURPMI; DNVALA annual average. National average prices, not farm-gate contracts.
          2050 values are constant-price translations, not price forecasts. Quantile intervals under-cover.
          County/region averages, no irrigation or variety effects. 2050s scenarios remain Sweden-only.
        </p>
      </div>
    </div>
    <footer>
      Sources: {provenance.get("yield_source")} · SMHI · {ext["soil_moisture"]["source"]} · SoilGrids · DST StatBank · DMI climateData · Jordbruksverket JO1001 · DST LPRIS31/LPRIS32 · Riksbank · DNVALA.
      Reproduce: pip install -r requirements.txt; python scripts/fetch_prices.py; python scripts/financial_risk.py; python scripts/make_case_study.py; streamlit run app.py.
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
