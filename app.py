"""
Recruiter-facing Streamlit demo for the Nordic yield, drought, SHAP and
CSRD/TCFD financial-risk outputs.

The app reads committed pipeline files only. It does not retrain models and
does not call external APIs.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIG = OUT / "figures"
PRICE_DIR = ROOT / "data" / "real" / "prices"

CROP_LABEL = {
    "winter_wheat": "Winter wheat",
    "spring_barley": "Spring barley",
    "oats": "Oats",
    "winter_rape": "Winter rape",
    "rape_total": "Rapeseed total",
    "potatoes": "Potatoes",
    "sugar_beet": "Sugar beet",
}


st.set_page_config(
    page_title="Nordic crop yield and physical-risk demo",
    page_icon="🌾",
    layout="wide",
)


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def crop_name(crop: str) -> str:
    return CROP_LABEL.get(crop, crop)


def fmt(value, digits=0, suffix="") -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    if digits == 0:
        return f"{value:,.0f}{suffix}"
    return f"{value:,.{digits}f}{suffix}"


def require(path: Path) -> bool:
    if path.exists():
        return True
    st.error(f"Missing committed output: `{path.relative_to(ROOT)}`")
    return False


def overview() -> None:
    comparison = load_csv(OUT / "model_comparison.csv")
    drought = load_csv(OUT / "drought_2018_summary.csv")
    headline = load_json(OUT / "financial_headline.json")
    st.subheader("What this demo shows")
    st.write(
        "County and regional crop-yield models for Sweden and Denmark, trained on "
        "official harvest statistics and weather. The same committed outputs feed "
        "the 2018 drought backtest, SHAP driver tables, the CSRD/TCFD financial "
        "layer, and the Swedish 2050s climate-only scenarios."
    )
    c1, c2, c3, c4 = st.columns(4)
    se_wheat = comparison[
        (comparison.country == "Sweden")
        & (comparison.crop == "winter_wheat")
        & (comparison.model == "xgboost")
    ].iloc[0]
    dk_barley = comparison[
        (comparison.country == "Denmark")
        & (comparison.crop == "spring_barley")
        & (comparison.model == "xgboost")
    ].iloc[0]
    se_2018 = drought[(drought.country == "Sweden") & (drought.crop == "winter_wheat")].iloc[0]
    fin = pd.DataFrame(headline["drought_2018"])
    se_fin = fin[(fin.country == "Sweden") & (fin.crop == "winter_wheat")].iloc[0]
    c1.metric("Sweden winter wheat XGBoost MAE", fmt(se_wheat.mae_kg_ha, 0, " kg/ha"))
    c2.metric("Denmark spring barley XGBoost MAE", fmt(dk_barley.mae_kg_ha, 0, " kg/ha"))
    c3.metric("Sweden 2018 winter wheat MAE", fmt(se_2018.xgb_mae, 0, " kg/ha"))
    c4.metric(
        "Sweden 2018 winter wheat realised RaR",
        fmt(se_fin.actual_revenue_at_risk_per_ha_local_mean, 0, " SEK/ha"),
    )
    st.caption(
        "Sweden: train ≤ 2004, test 2005–2025. Denmark: train ≤ 2016, test 2017–2025. "
        "2050s financial scenarios are Sweden-only because no Danish RCP ensemble was retrieved."
    )
    left, right = st.columns(2)
    with left:
        st.image(str(FIG / "nordic_model_comparison.png"), caption="Upgraded XGBoost MAE as a percent of mean yield")
    with right:
        st.image(str(FIG / "drought_2018_upgrade.png"), caption="2018 drought: actual vs upgraded XGBoost vs Q10")


def models() -> None:
    comparison = load_csv(OUT / "model_comparison.csv")
    intervals = load_csv(OUT / "quantile_interval_coverage.csv")
    country = st.selectbox("Country", ["Sweden", "Denmark"], key="model_country")
    view = comparison[comparison.country == country].copy()
    view["crop"] = view["crop"].map(crop_name)
    st.dataframe(
        view[
            [
                "crop",
                "model",
                "mae_kg_ha",
                "rmse_kg_ha",
                "mae_pct_mean",
                "r2",
                "n",
                "mean_yield_kg_ha",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("**80% quantile-interval coverage on the out-of-time test set**")
    cov = intervals[intervals.country == country].copy()
    cov["crop"] = cov["crop"].map(crop_name)
    st.dataframe(cov, use_container_width=True, hide_index=True)
    st.caption("The nominal 80% intervals under-cover. They are not calibrated tail probabilities.")
    preds = load_csv(OUT / "test_predictions.csv")
    crop = st.selectbox(
        "Crop",
        sorted(preds[preds.country == country].crop.unique()),
        format_func=crop_name,
        key="model_crop",
    )
    series = preds[(preds.country == country) & (preds.crop == crop)]
    yearly = series.groupby("year", as_index=False)[["actual_kg_ha", "xgboost_kg_ha", "q10_kg_ha", "q90_kg_ha"]].mean()
    st.line_chart(yearly.set_index("year"))
    st.caption("Mean across modelled counties or regions. Quantile bands are the 10th and 90th percentiles.")


def drought() -> None:
    summary = load_csv(OUT / "drought_2018_summary.csv")
    backtest = load_csv(OUT / "drought_2018_backtest.csv")
    ablation = load_csv(OUT / "drought_2018_ablation.csv")
    country = st.selectbox("Country", ["Sweden", "Denmark"], key="drought_country")
    view = summary[summary.country == country].copy()
    view["crop"] = view["crop"].map(crop_name)
    st.dataframe(view, use_container_width=True, hide_index=True)
    if country == "Sweden":
        st.markdown("**Ablation versus the original three-cereal models**")
        abl = ablation.copy()
        abl["crop"] = abl["crop"].map(crop_name)
        st.dataframe(abl, use_container_width=True, hide_index=True)
        st.image(str(FIG / "drought_2018_upgrade.png"), caption="Swedish 2018 drought upgrade")
    crop = st.selectbox(
        "Crop",
        sorted(backtest[backtest.country == country].crop.unique()),
        format_func=crop_name,
        key="drought_crop",
    )
    detail = backtest[(backtest.country == country) & (backtest.crop == crop)].copy()
    st.dataframe(detail, use_container_width=True, hide_index=True)
    chart = detail.set_index("county")[["actual_kg_ha", "xgb_kg_ha", "q10_kg_ha", "last5_kg_ha"]]
    st.bar_chart(chart)


def shap_view() -> None:
    shap = load_csv(OUT / "shap_importance.csv")
    country = st.selectbox("Country", ["Sweden", "Denmark"], key="shap_country")
    crop = st.selectbox(
        "Crop",
        sorted(shap[shap.country == country].crop.unique()),
        format_func=crop_name,
        key="shap_crop",
    )
    view = shap[(shap.country == country) & (shap.crop == crop)].sort_values(
        "mean_abs_shap", ascending=False
    )
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.bar_chart(view.set_index("feature")["mean_abs_shap"])
    fig_name = FIG / f"shap_{crop}.png"
    beeswarm = FIG / f"shap_beeswarm_{crop}.png"
    cols = st.columns(2)
    if fig_name.exists():
        cols[0].image(str(fig_name), caption=f"SHAP importance: {crop_name(crop)}")
    if beeswarm.exists():
        cols[1].image(str(beeswarm), caption=f"SHAP beeswarm: {crop_name(crop)}")
    elif country == "Sweden" and crop in {"winter_wheat", "spring_barley", "oats"}:
        st.image(str(FIG / "shap_summary.png"), caption="Original three-cereal SHAP summary")
    st.caption(
        "SHAP values are mean absolute contributions from the upgraded XGBoost models. "
        "Original three-cereal figures remain in outputs/figures."
    )


def finance() -> None:
    prices = load_csv(OUT / "financial_prices_used.csv")
    s2018 = load_csv(OUT / "revenue_at_risk_2018_summary.csv")
    d2018 = load_csv(OUT / "revenue_at_risk_2018.csv")
    s2050 = load_csv(OUT / "revenue_at_risk_2050_summary.csv")
    gaps = load_json(OUT / "financial_gaps.json")
    st.write(
        "Revenue-at-risk pairs the yield shock with the official annual settlement "
        "price. Per-hectare figures use the official currency and EUR at the official "
        "exchange rate for the same year. Portfolio totals use official harvested area."
    )
    st.markdown("**Official prices and exchange rates used**")
    show = prices.copy()
    show["crop"] = show["crop"].map(crop_name)
    st.dataframe(
        show[
            [
                "country",
                "crop",
                "year",
                "product",
                "price_per_100kg",
                "currency",
                "unit",
                "source",
                "fx_local_per_eur",
                "price_eur_per_100kg",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("**2018 drought revenue-at-risk**")
    view = s2018.copy()
    view["crop"] = view["crop"].map(crop_name)
    st.dataframe(view, use_container_width=True, hide_index=True)
    if (FIG / "revenue_at_risk_2018_sweden.png").exists():
        st.image(
            str(FIG / "revenue_at_risk_2018_sweden.png"),
            caption="Sweden 2018 mean revenue-at-risk per hectare at official 2018 prices",
        )
    country = st.selectbox("Country", ["Sweden", "Denmark"], key="fin_country")
    crop = st.selectbox(
        "Crop",
        sorted(d2018[d2018.country == country].crop.unique()),
        format_func=crop_name,
        key="fin_crop",
    )
    detail = d2018[(d2018.country == country) & (d2018.crop == crop)]
    st.dataframe(
        detail[
            [
                "region",
                "actual_kg_ha",
                "xgb_kg_ha",
                "last5_kg_ha",
                "area_ha",
                "price_per_100kg",
                "currency",
                "actual_shock_kg_ha",
                "actual_revenue_at_risk_per_ha_local",
                "actual_revenue_at_risk_per_ha_eur",
                "actual_portfolio_revenue_at_risk_local",
                "actual_production_shock_tonnes",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("**Sweden 2050s constant-price financial scenarios**")
    st.dataframe(s2050, use_container_width=True, hide_index=True)
    if (FIG / "revenue_change_2050_sweden.png").exists():
        st.image(
            str(FIG / "revenue_change_2050_sweden.png"),
            caption="Climate-only revenue change at constant 2025 official prices",
        )
    st.warning(
        "Danish 2050 financial scenarios are not reported. No Danish SMHI-equivalent "
        "2050 regional RCP ensemble was retrieved."
    )
    with st.expander("Documented gaps and valuation notes"):
        st.json(gaps)


def scenarios() -> None:
    summary = load_csv(OUT / "forecast_2050_summary.csv")
    detail = load_csv(OUT / "predictions_2050.csv")
    finance = load_csv(OUT / "revenue_at_risk_2050_summary.csv")
    st.write(
        "These are Swedish climate-only SMHI RCP4.5 and RCP8.5 scenarios for the "
        "original three cereals. Technology is held at the 2015–2024 baseline. "
        "Denmark has no equivalent 2050 regional ensemble in this repository."
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.image(str(FIG / "forecast_2050.png"), caption="2050s climate-only yield impact")
    st.image(str(FIG / "forecast_2050_map.png"), caption="RCP8.5 county yield change")
    st.markdown("**Constant-price revenue translation, 2025 official prices**")
    st.dataframe(finance, use_container_width=True, hide_index=True)
    crop = st.selectbox("Crop", sorted(detail.crop.unique()), format_func=crop_name)
    scenario = st.selectbox("Scenario", sorted(detail.scenario.unique()))
    view = detail[(detail.crop == crop) & (detail.scenario == scenario)]
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.bar_chart(view.set_index("county")["climate_only_pct"])


def sources() -> None:
    provenance = load_json(PRICE_DIR / "price_provenance.json")
    gaps = load_json(OUT / "financial_gaps.json")
    st.markdown(
        """
- Swedish yields: SCB SkordarL2
- Swedish weather: SMHI, ERA5-Land only for documented gaps
- Soil moisture: ERA5-Land
- Soil context: SoilGrids 2.0
- Danish yields: Statistics Denmark HST77 / HST88 / GROV88
- Danish weather: DMI climateData
- Swedish prices: Jordbruksverket JO1001L1 annual settlement prices
- Danish 2018 prices: Statistics Denmark LPRIS31
- Danish 2025 prices: Statistics Denmark LPRIS32
- SEK/EUR: Sveriges Riksbank SEKEURPMI daily observations, annual mean
- DKK/EUR: Statistics Denmark DNVALA / Danmarks Nationalbank annual average
- 2050s climate: SMHI Climate Change Scenario Tool, Sweden only
        """
    )
    st.markdown("**Price provenance**")
    st.json(provenance)
    st.markdown("**Financial gaps**")
    st.json(gaps)
    st.info(
        "The demo runs from committed outputs. Retraining and live downloads are "
        "not required. Streamlit Community Cloud deployment is a remaining step "
        "and is not part of this repository run."
    )


def main() -> None:
    st.title("Nordic crop yields, drought risk, and revenue-at-risk")
    st.caption(
        "Sweden and Denmark · official statistics only · committed pipeline outputs · "
        "no retraining and no API keys"
    )
    needed = [
        OUT / "model_comparison.csv",
        OUT / "drought_2018_summary.csv",
        OUT / "shap_importance.csv",
        OUT / "financial_headline.json",
        OUT / "forecast_2050_summary.csv",
    ]
    if not all(require(path) for path in needed):
        st.stop()

    tabs = st.tabs(
        [
            "Overview",
            "Models",
            "2018 drought",
            "SHAP drivers",
            "Financial risk",
            "2050 scenarios",
            "Sources",
        ]
    )
    with tabs[0]:
        overview()
    with tabs[1]:
        models()
    with tabs[2]:
        drought()
    with tabs[3]:
        shap_view()
    with tabs[4]:
        finance()
    with tabs[5]:
        scenarios()
    with tabs[6]:
        sources()


if __name__ == "__main__":
    main()
