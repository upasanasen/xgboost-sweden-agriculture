"""
CSRD / TCFD physical-risk financial layer.

Pairs committed yield-shock predictions with official settlement prices and
official EUR exchange rates. Every figure is computed from pipeline outputs
and cached official price tables. Missing prices stay missing.

Definitions
-----------
* Price: official annual settlement / output price, converted from currency
  per 100 kg to currency per kg.
* Area: official harvested area. Sweden uses SCB production and yield.
  Denmark uses DST production and yield when production is published;
  otherwise HST77 area × 1,000 or HST88/GROV88 area in hectares.
* 2018 yield shock: official 2018 yield minus the last-five-year baseline
  already stored in the drought backtest. The model-implied shock uses the
  upgraded XGBoost prediction minus the same baseline.
* 2050 yield shock: SMHI climate-only 2050s yield minus the 2015–2024
  official baseline. These scenarios exist for Swedish winter wheat, spring
  barley and oats only.
* Revenue change per hectare = yield shock × price.
* Revenue-at-risk per hectare = max(0, −revenue change). A yield gain is
  reported as a negative risk (zero downside), not as a loss.
* Portfolio / supply-chain exposure = sum over counties or regions of
  yield shock × area × price, and the corresponding production shock in tonnes.
* 2050 valuation uses 2025 official prices and 2025 official EUR rates as a
  constant-price translation. It is not a 2050 price forecast.

EUR figures are omitted when the official exchange rate is missing.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "real"
PRICE_DIR = REAL / "prices"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

CROP_LABEL = {
    "winter_wheat": "Winter wheat",
    "spring_barley": "Spring barley",
    "oats": "Oats",
    "winter_rape": "Winter rape",
    "rape_total": "Rapeseed total",
    "potatoes": "Potatoes",
    "sugar_beet": "Sugar beet",
}


def log(msg: str) -> None:
    print(f"[finance] {msg}", flush=True)


def sweden_area() -> pd.DataFrame:
    frames = [
        pd.read_csv(REAL / "yields_county_year.csv"),
        pd.read_csv(REAL / "yields_county_year_extra.csv"),
    ]
    y = pd.concat(frames, ignore_index=True)
    y["area_ha"] = np.where(
        (y["yield_kg_ha"] > 0) & y["production_tonnes"].notna(),
        y["production_tonnes"] * 1000.0 / y["yield_kg_ha"],
        np.nan,
    )
    y["country"] = "Sweden"
    y["region"] = y["county"]
    return y[
        ["country", "region", "crop", "year", "yield_kg_ha", "production_tonnes", "area_ha"]
    ]


def denmark_area() -> pd.DataFrame:
    y = pd.read_csv(REAL / "denmark" / "yields_region_year.csv")
    area = []
    for rec in y.itertuples(index=False):
        if pd.notna(rec.production_million_kg) and rec.yield_kg_ha and rec.yield_kg_ha > 0:
            area.append(float(rec.production_million_kg) * 1_000_000.0 / float(rec.yield_kg_ha))
        elif pd.notna(rec.area_published):
            if rec.source_table == "HST77":
                area.append(float(rec.area_published) * 1000.0)
            else:
                area.append(float(rec.area_published))
        else:
            area.append(np.nan)
    y = y.copy()
    y["area_ha"] = area
    y["country"] = "Denmark"
    y["production_tonnes"] = y["production_million_kg"] * 1000.0
    return y[
        ["country", "region", "crop", "year", "yield_kg_ha", "production_tonnes", "area_ha"]
    ]


def load_prices() -> pd.DataFrame:
    path = PRICE_DIR / "prices_used.csv"
    if not path.exists():
        raise FileNotFoundError("Run python scripts/fetch_prices.py first")
    return pd.read_csv(path)


def attach_price(df: pd.DataFrame, prices: pd.DataFrame, year: int) -> pd.DataFrame:
    p = prices[prices["year"] == year][
        [
            "country",
            "crop",
            "year",
            "product",
            "price_per_100kg",
            "price_per_kg",
            "currency",
            "source",
            "source_url",
            "fx_local_per_eur",
            "price_eur_per_100kg",
            "note",
        ]
    ].rename(columns={"year": "price_year"})
    return df.merge(p, on=["country", "crop"], how="left")


def money_cols(df: pd.DataFrame, local_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in local_cols:
        eur_col = col.replace("_local", "_eur")
        out[eur_col] = np.where(
            out["fx_local_per_eur"].notna() & out[col].notna(),
            out[col] / out["fx_local_per_eur"],
            np.nan,
        )
    return out


def revenue_at_risk_2018(prices: pd.DataFrame, area: pd.DataFrame) -> pd.DataFrame:
    drought = pd.read_csv(OUT / "drought_2018_backtest.csv")
    drought = drought.rename(columns={"county": "region"})
    area_2018 = area[area["year"] == 2018][
        ["country", "region", "crop", "area_ha", "production_tonnes"]
    ]
    df = drought.merge(area_2018, on=["country", "region", "crop"], how="left")
    df = attach_price(df, prices, 2018)
    df["actual_shock_kg_ha"] = df["actual_kg_ha"] - df["last5_kg_ha"]
    df["xgb_shock_kg_ha"] = df["xgb_kg_ha"] - df["last5_kg_ha"]
    df["q10_shock_kg_ha"] = df["q10_kg_ha"] - df["last5_kg_ha"]
    for kind in ("actual", "xgb", "q10"):
        shock = df[f"{kind}_shock_kg_ha"]
        df[f"{kind}_revenue_change_per_ha_local"] = shock * df["price_per_kg"]
        df[f"{kind}_revenue_at_risk_per_ha_local"] = np.maximum(
            0.0, -df[f"{kind}_revenue_change_per_ha_local"]
        )
        df[f"{kind}_production_shock_tonnes"] = shock * df["area_ha"] / 1000.0
        df[f"{kind}_portfolio_revenue_change_local"] = (
            shock * df["area_ha"] * df["price_per_kg"]
        )
        df[f"{kind}_portfolio_revenue_at_risk_local"] = np.maximum(
            0.0, -df[f"{kind}_portfolio_revenue_change_local"]
        )
    local_cols = [c for c in df.columns if c.endswith("_local")]
    df = money_cols(df, local_cols)
    df["price_year"] = 2018
    df["scenario"] = "2018_drought"
    return df


def baseline_area_2015_2024(area: pd.DataFrame) -> pd.DataFrame:
    hist = area[(area["year"] >= 2015) & (area["year"] <= 2024) & area["area_ha"].notna()]
    return (
        hist.groupby(["country", "region", "crop"], as_index=False)
        .agg(
            area_ha=("area_ha", "mean"),
            n_area_years=("area_ha", "count"),
            production_tonnes=("production_tonnes", "mean"),
        )
    )


def revenue_at_risk_2050(prices: pd.DataFrame, area: pd.DataFrame) -> pd.DataFrame:
    fut = pd.read_csv(OUT / "predictions_2050.csv")
    fut["country"] = "Sweden"
    fut = fut.rename(columns={"county": "region"})
    base_area = baseline_area_2015_2024(area)
    df = fut.merge(base_area, on=["country", "region", "crop"], how="left")
    df = attach_price(df, prices, 2025)
    df["yield_shock_kg_ha"] = df["climate_only_yield_kg_ha"] - df["baseline_2015_2024_kg_ha"]
    df["revenue_change_per_ha_local"] = df["yield_shock_kg_ha"] * df["price_per_kg"]
    df["revenue_at_risk_per_ha_local"] = np.maximum(0.0, -df["revenue_change_per_ha_local"])
    df["production_shock_tonnes"] = df["yield_shock_kg_ha"] * df["area_ha"] / 1000.0
    df["portfolio_revenue_change_local"] = (
        df["yield_shock_kg_ha"] * df["area_ha"] * df["price_per_kg"]
    )
    df["portfolio_revenue_at_risk_local"] = np.maximum(
        0.0, -df["portfolio_revenue_change_local"]
    )
    # Ensemble low is the lower climate-only yield; use it as a downside envelope.
    # yield_p10/p90 in predictions_2050 are ensemble bands, not ordered names.
    low = df[["yield_p10_kg_ha", "yield_p90_kg_ha"]].min(axis=1)
    df["ensemble_low_shock_kg_ha"] = low - df["baseline_2015_2024_kg_ha"]
    df["ensemble_low_revenue_change_per_ha_local"] = (
        df["ensemble_low_shock_kg_ha"] * df["price_per_kg"]
    )
    df["ensemble_low_revenue_at_risk_per_ha_local"] = np.maximum(
        0.0, -df["ensemble_low_revenue_change_per_ha_local"]
    )
    local_cols = [c for c in df.columns if c.endswith("_local")]
    df = money_cols(df, local_cols)
    df["price_year"] = 2025
    df["valuation"] = "constant_2025_official_prices"
    return df


def summarise_2018(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (country, crop), g in detail.groupby(["country", "crop"]):
        priced = g[g["price_per_kg"].notna()]
        area_ok = priced[priced["area_ha"].notna()]
        rec = {
            "country": country,
            "crop": crop,
            "n_regions": int(g["region"].nunique()),
            "n_priced": int(len(priced)),
            "n_with_area": int(len(area_ok)),
            "price_year": 2018,
            "product": None if priced.empty else priced["product"].iloc[0],
            "price_per_100kg": None if priced.empty else float(priced["price_per_100kg"].iloc[0]),
            "currency": None if priced.empty else priced["currency"].iloc[0],
            "price_source": None if priced.empty else priced["source"].iloc[0],
            "fx_local_per_eur": None if priced.empty else priced["fx_local_per_eur"].iloc[0],
            "actual_shock_kg_ha_mean": float(g["actual_shock_kg_ha"].mean()),
            "xgb_shock_kg_ha_mean": float(g["xgb_shock_kg_ha"].mean()),
            "actual_revenue_change_per_ha_local_mean": (
                None if priced.empty else float(priced["actual_revenue_change_per_ha_local"].mean())
            ),
            "actual_revenue_at_risk_per_ha_local_mean": (
                None if priced.empty else float(priced["actual_revenue_at_risk_per_ha_local"].mean())
            ),
            "xgb_revenue_change_per_ha_local_mean": (
                None if priced.empty else float(priced["xgb_revenue_change_per_ha_local"].mean())
            ),
            "xgb_revenue_at_risk_per_ha_local_mean": (
                None if priced.empty else float(priced["xgb_revenue_at_risk_per_ha_local"].mean())
            ),
            "actual_revenue_at_risk_per_ha_eur_mean": (
                None
                if priced.empty
                else float(priced["actual_revenue_at_risk_per_ha_eur"].mean())
            ),
            "xgb_revenue_at_risk_per_ha_eur_mean": (
                None if priced.empty else float(priced["xgb_revenue_at_risk_per_ha_eur"].mean())
            ),
            "actual_portfolio_revenue_change_local": (
                None if area_ok.empty else float(area_ok["actual_portfolio_revenue_change_local"].sum())
            ),
            "actual_portfolio_revenue_at_risk_local": (
                None if area_ok.empty else float(area_ok["actual_portfolio_revenue_at_risk_local"].sum())
            ),
            "xgb_portfolio_revenue_change_local": (
                None if area_ok.empty else float(area_ok["xgb_portfolio_revenue_change_local"].sum())
            ),
            "actual_portfolio_revenue_change_eur": (
                None if area_ok.empty else float(area_ok["actual_portfolio_revenue_change_eur"].sum())
            ),
            "actual_portfolio_revenue_at_risk_eur": (
                None if area_ok.empty else float(area_ok["actual_portfolio_revenue_at_risk_eur"].sum())
            ),
            "actual_production_shock_tonnes": (
                None if area_ok.empty else float(area_ok["actual_production_shock_tonnes"].sum())
            ),
            "xgb_production_shock_tonnes": (
                None if area_ok.empty else float(area_ok["xgb_production_shock_tonnes"].sum())
            ),
            "area_ha_sum": None if area_ok.empty else float(area_ok["area_ha"].sum()),
        }
        rows.append(rec)
    return pd.DataFrame(rows)


def summarise_2050(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (crop, scenario), g in detail.groupby(["crop", "scenario"]):
        priced = g[g["price_per_kg"].notna()]
        area_ok = priced[priced["area_ha"].notna()]
        rec = {
            "country": "Sweden",
            "crop": crop,
            "scenario": scenario,
            "n_counties": int(g["region"].nunique()),
            "n_priced": int(len(priced)),
            "n_with_area": int(len(area_ok)),
            "price_year": 2025,
            "product": None if priced.empty else priced["product"].iloc[0],
            "price_per_100kg": None if priced.empty else float(priced["price_per_100kg"].iloc[0]),
            "currency": "SEK",
            "price_source": None if priced.empty else priced["source"].iloc[0],
            "fx_local_per_eur": None if priced.empty else priced["fx_local_per_eur"].iloc[0],
            "baseline_2015_2024_kg_ha": float(g["baseline_2015_2024_kg_ha"].mean()),
            "climate_only_2050_kg_ha": float(g["climate_only_yield_kg_ha"].mean()),
            "yield_shock_kg_ha_mean": float(g["yield_shock_kg_ha"].mean()),
            "revenue_change_per_ha_sek_mean": (
                None if priced.empty else float(priced["revenue_change_per_ha_local"].mean())
            ),
            "revenue_at_risk_per_ha_sek_mean": (
                None if priced.empty else float(priced["revenue_at_risk_per_ha_local"].mean())
            ),
            "revenue_change_per_ha_eur_mean": (
                None if priced.empty else float(priced["revenue_change_per_ha_eur"].mean())
            ),
            "revenue_at_risk_per_ha_eur_mean": (
                None if priced.empty else float(priced["revenue_at_risk_per_ha_eur"].mean())
            ),
            "ensemble_low_revenue_at_risk_per_ha_sek_mean": (
                None
                if priced.empty
                else float(priced["ensemble_low_revenue_at_risk_per_ha_local"].mean())
            ),
            "portfolio_revenue_change_sek": (
                None if area_ok.empty else float(area_ok["portfolio_revenue_change_local"].sum())
            ),
            "portfolio_revenue_at_risk_sek": (
                None if area_ok.empty else float(area_ok["portfolio_revenue_at_risk_local"].sum())
            ),
            "portfolio_revenue_change_eur": (
                None if area_ok.empty else float(area_ok["portfolio_revenue_change_eur"].sum())
            ),
            "portfolio_revenue_at_risk_eur": (
                None if area_ok.empty else float(area_ok["portfolio_revenue_at_risk_eur"].sum())
            ),
            "production_shock_tonnes": (
                None if area_ok.empty else float(area_ok["production_shock_tonnes"].sum())
            ),
            "area_ha_sum": None if area_ok.empty else float(area_ok["area_ha"].sum()),
            "valuation": "constant_2025_official_prices",
        }
        rows.append(rec)
    return pd.DataFrame(rows)


def make_figures(sum_2018: pd.DataFrame, sum_2050: pd.DataFrame) -> None:
    se = sum_2018[sum_2018.country == "Sweden"].copy()
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(len(se))
    ax.bar(x - 0.18, se["actual_revenue_at_risk_per_ha_local_mean"], 0.36, label="Realised 2018", color="#9a3412")
    ax.bar(x + 0.18, se["xgb_revenue_at_risk_per_ha_local_mean"], 0.36, label="XGBoost-implied", color="#1f6f4a")
    ax.set_xticks(x)
    ax.set_xticklabels([CROP_LABEL.get(c, c) for c in se["crop"]], rotation=20, ha="right")
    ax.set_ylabel("Mean revenue-at-risk (SEK/ha)")
    ax.set_title("Sweden 2018 drought: revenue-at-risk at official 2018 prices")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "revenue_at_risk_2018_sweden.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    labels = [f"{CROP_LABEL.get(r.crop, r.crop)}\n{r.scenario}" for r in sum_2050.itertuples()]
    colors = ["#1f6f4a" if v >= 0 else "#9a3412" for v in sum_2050["revenue_change_per_ha_sek_mean"]]
    ax.bar(np.arange(len(sum_2050)), sum_2050["revenue_change_per_ha_sek_mean"], color=colors)
    ax.axhline(0, color="#44403c", lw=0.8)
    ax.set_xticks(np.arange(len(sum_2050)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Mean revenue change (SEK/ha)")
    ax.set_title("Sweden 2050s climate-only revenue change at constant 2025 prices")
    fig.tight_layout()
    fig.savefig(FIG / "revenue_change_2050_sweden.png", dpi=180)
    plt.close(fig)


def write_gaps(prices: pd.DataFrame, d2018: pd.DataFrame, d2050: pd.DataFrame) -> dict:
    gaps = []
    provenance = json.loads((PRICE_DIR / "price_provenance.json").read_text(encoding="utf-8"))
    gaps.extend(provenance.get("gaps", []))
    missing_price_2018 = d2018[d2018["price_per_kg"].isna()][["country", "crop"]].drop_duplicates()
    for rec in missing_price_2018.itertuples(index=False):
        gaps.append(
            {
                "country": rec.country,
                "crop": rec.crop,
                "year": 2018,
                "gap": "2018 financial figures omitted because the official price is missing",
            }
        )
    missing_area_2018 = d2018[d2018["area_ha"].isna()][["country", "crop", "region"]]
    if not missing_area_2018.empty:
        gaps.append(
            {
                "country": "mixed",
                "crop": None,
                "year": 2018,
                "gap": (
                    f"{len(missing_area_2018)} drought rows lack official area; "
                    "portfolio totals use only rows with official area"
                ),
                "rows": missing_area_2018.to_dict(orient="records"),
            }
        )
    gaps.append(
        {
            "country": "Denmark",
            "crop": None,
            "year": 2050,
            "gap": (
                "No Danish SMHI-equivalent 2050 regional RCP ensemble was retrieved, "
                "so 2050 financial scenarios remain Sweden-only"
            ),
        }
    )
    extra_se = ["winter_rape", "potatoes", "sugar_beet"]
    for crop in extra_se:
        gaps.append(
            {
                "country": "Sweden",
                "crop": crop,
                "year": 2050,
                "gap": (
                    "2050s SMHI climate-only scenarios were produced only for the original "
                    "three cereals, so no 2050 financial figure is reported for this crop"
                ),
            }
        )
    payload = {
        "gaps": gaps,
        "denmark_2050_financial_scenarios": "Sweden-only",
        "price_years": {"drought_2018": 2018, "scenarios_2050": 2025},
        "notes": [
            "National official average prices, not county farm-gate contracts.",
            "2050 values are constant-price translations of climate-only yield shocks.",
            "JO1001 2025 cereal prices may still be preliminary.",
        ],
    }
    (OUT / "financial_gaps.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    prices = load_prices()
    area = pd.concat([sweden_area(), denmark_area()], ignore_index=True)
    d2018 = revenue_at_risk_2018(prices, area)
    d2050 = revenue_at_risk_2050(prices, area)
    s2018 = summarise_2018(d2018)
    s2050 = summarise_2050(d2050)

    d2018.to_csv(OUT / "revenue_at_risk_2018.csv", index=False)
    s2018.to_csv(OUT / "revenue_at_risk_2018_summary.csv", index=False)
    d2050.to_csv(OUT / "revenue_at_risk_2050.csv", index=False)
    s2050.to_csv(OUT / "revenue_at_risk_2050_summary.csv", index=False)
    prices.to_csv(OUT / "financial_prices_used.csv", index=False)

    gaps = write_gaps(prices, d2018, d2050)
    make_figures(s2018, s2050)

    headline = {
        "method": (
            "Yield shock × official annual price. Revenue-at-risk is the downside "
            "only. 2050 uses constant 2025 prices."
        ),
        "prices_used": prices.to_dict(orient="records"),
        "drought_2018": s2018.to_dict(orient="records"),
        "scenarios_2050": s2050.to_dict(orient="records"),
        "gaps": gaps,
    }
    (OUT / "financial_headline.json").write_text(
        json.dumps(headline, indent=2, default=str), encoding="utf-8"
    )
    log("wrote financial outputs")
    print(s2018.to_string(index=False))
    print(s2050.to_string(index=False))


if __name__ == "__main__":
    main()
