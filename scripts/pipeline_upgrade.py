"""
Phase 1–2 upgrade: drought features, extra Swedish crops, quantile
intervals, and a Denmark out-of-time benchmark.

The original three-cereal Swedish models are reproduced first by
pipeline.py and copied to outputs/sweden_original_*. This module then
fits the upgraded models. Every metric is computed from the cached
official tables.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

import pipeline as base

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "real"
DK = REAL / "denmark"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
MODELS = ROOT / "models"

SE_TRAIN_END = 2004
SE_TEST = (2005, 2025)
DK_TRAIN_END = 2016
DK_TEST = (2017, 2025)

SWEDEN_CROPS = [
    "winter_wheat", "spring_barley", "oats",
    "winter_rape", "potatoes", "sugar_beet",
]
DENMARK_CROPS = [
    "winter_wheat", "spring_barley", "oats",
    "rape_total", "potatoes", "sugar_beet",
]
CROP_LABEL = {
    "winter_wheat": "Winter wheat",
    "spring_barley": "Spring barley",
    "oats": "Oats",
    "winter_rape": "Winter rape",
    "rape_total": "Rapeseed total",
    "potatoes": "Potatoes",
    "sugar_beet": "Sugar beet",
}
WINTER_CROPS = {"winter_wheat", "winter_rape"}

# Approximate Nordic calendar windows. These are crop calendars, not
# field-observed phenology.
FLOWER_WINDOWS = {
    "winter_wheat": ("06-01", "06-30"),
    "spring_barley": ("06-20", "07-20"),
    "oats": ("06-25", "07-25"),
    "winter_rape": ("05-01", "05-31"),
    "rape_total": ("05-01", "05-31"),
    "potatoes": ("07-01", "07-31"),
    "sugar_beet": ("07-01", "08-31"),
}

UPGRADE_FEATURES_WINTER = base.WINTER_FEATURES + [
    "flower_heat_anom", "flower_dry_spell_anom", "flower_tmean_anom",
    "soil_moist_flower_anom", "spei3_gs_anom", "soil_clay", "soil_soc",
]
UPGRADE_FEATURES_SPRING = base.SPRING_FEATURES + [
    "flower_heat_anom", "flower_dry_spell_anom", "flower_tmean_anom",
    "soil_moist_flower_anom", "spei3_gs_anom", "soil_clay", "soil_soc",
]

DK_LAT = {
    "Nordsjaelland": 55.85, "Bornholm": 55.13, "Sjaelland": 55.40, "Fyn": 55.33,
    "Sydjylland": 55.30, "Ostjylland": 56.20, "Vestjylland": 56.20, "Nordjylland": 57.20,
}


def log(msg: str) -> None:
    print(f"[upgrade] {msg}", flush=True)


def rmse(y, p) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


def season_bounds(crop: str, year: int) -> tuple[str, str, str, str]:
    if crop in WINTER_CROPS or crop == "rape_total":
        gs_start, gs_end = f"{year}-03-01", f"{year}-08-31" if crop != "winter_rape" else f"{year}-07-31"
        spring_start, spring_end = f"{year}-03-01", f"{year}-05-31"
    elif crop == "potatoes":
        gs_start, gs_end = f"{year}-05-01", f"{year}-09-30"
        spring_start, spring_end = f"{year}-05-01", f"{year}-06-30"
    elif crop == "sugar_beet":
        gs_start, gs_end = f"{year}-04-01", f"{year}-10-31"
        spring_start, spring_end = f"{year}-04-01", f"{year}-06-30"
    else:
        gs_start, gs_end = f"{year}-04-01", f"{year}-08-31"
        spring_start, spring_end = f"{year}-04-01", f"{year}-05-31"
    return gs_start, gs_end, spring_start, spring_end


def flower_bounds(crop: str, year: int) -> tuple[str, str]:
    start, end = FLOWER_WINDOWS[crop]
    return f"{year}-{start}", f"{year}-{end}"


def thornthwaite_pet(monthly_t: pd.Series) -> pd.Series:
    """Monthly Thornthwaite PET (mm). T in °C."""
    t = monthly_t.clip(lower=0)
    heat = (t / 5.0) ** 1.514
    I = float(heat.sum())
    if I <= 0:
        return pd.Series(0.0, index=monthly_t.index)
    a = 6.75e-7 * I**3 - 7.71e-5 * I**2 + 1.792e-2 * I + 0.49239
    pet = 16.0 * ((10.0 * t / I) ** a)
    return pet.where(monthly_t > 0, 0.0)


def monthly_spei3(daily: pd.DataFrame) -> pd.DataFrame:
    """SPEI-3 as a training-standardised Thornthwaite water-balance z-score."""
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["month"] = d["date"].dt.to_period("M").astype(str)
    monthly = d.groupby("month", as_index=False).agg(
        tmean_c=("tmean_c", "mean"),
        precip_mm=("precip_mm", "sum"),
    )
    monthly["year"] = monthly["month"].str.slice(0, 4).astype(int)
    monthly["pet_mm"] = np.nan
    for year, g in monthly.groupby("year"):
        pet = thornthwaite_pet(g.set_index("month")["tmean_c"])
        monthly.loc[g.index, "pet_mm"] = pet.to_numpy()
    monthly["wb"] = monthly["precip_mm"] - monthly["pet_mm"]
    monthly["wb3"] = monthly["wb"].rolling(3, min_periods=3).sum()
    return monthly


def add_spei_z(monthly: pd.DataFrame, train_end: int) -> pd.DataFrame:
    out = monthly.copy()
    train = out[out["year"] <= train_end]
    mu = float(train["wb3"].mean())
    sd = float(train["wb3"].std(ddof=0)) or 1.0
    out["spei3"] = (out["wb3"] - mu) / sd
    return out


def features_upgrade(daily_c: pd.DataFrame, soil_c: pd.DataFrame | None, crop: str, year: int) -> dict | None:
    feat = base.features_from_daily(daily_c, "winter_wheat" if crop in WINTER_CROPS or crop == "rape_total" else "spring_barley", year)
    # Rebuild season features for non-cereal calendars.
    gs_start, gs_end, spring_start, spring_end = season_bounds(crop, year)
    gs = base.season_slice(daily_c, gs_start, gs_end)
    if gs["tmean_c"].notna().sum() < 0.85 * max(len(gs), 1) or gs["precip_mm"].notna().sum() < 0.85 * max(len(gs), 1):
        return None
    t = gs["tmean_c"].to_numpy(dtype=float)
    p = gs["precip_mm"].to_numpy(dtype=float)
    gdd = float(np.nansum(np.maximum(t - 5.0, 0.0)))
    heat = int(np.nansum(t > 20.0))
    dry = base.longest_dry_spell(p)
    precip_gs = float(np.nansum(p))
    spring = base.season_slice(daily_c, spring_start, spring_end)
    summer = base.season_slice(daily_c, f"{year}-06-01", f"{year}-08-31")
    may_jul = base.season_slice(daily_c, f"{year}-05-01", f"{year}-07-31")
    row = {
        "gdd_gs": gdd,
        "precip_spring_mm": float(spring["precip_mm"].sum()),
        "precip_summer_mm": float(summer["precip_mm"].sum()) if not summer.empty else np.nan,
        "precip_may_jul_mm": float(may_jul["precip_mm"].sum()),
        "heat_days_gs": heat,
        "dry_spell_gs": dry,
        "water_balance_gs": precip_gs - 0.45 * gdd,
        "gs_tmean_c": float(np.nanmean(t)),
        "precip_gs_mm": precip_gs,
    }
    if crop in WINTER_CROPS or crop == "rape_total":
        autumn = base.season_slice(daily_c, f"{year-1}-09-01", f"{year-1}-11-30")
        winter = base.season_slice(daily_c, f"{year-1}-12-01", f"{year}-03-01")
        winter = winter[winter["date"] < f"{year}-03-01"]
        if winter["tmean_c"].notna().sum() < 0.8 * max(len(winter), 1):
            return None
        row.update(
            {
                "precip_autumn_mm": float(autumn["precip_mm"].sum()),
                "precip_winter_mm": float(winter["precip_mm"].sum()),
                "winter_cold_days": int((winter["tmean_c"] < -10).sum()),
                "winter_tmean_c": float(winter["tmean_c"].mean()),
            }
        )
    f0, f1 = flower_bounds(crop, year)
    flower = base.season_slice(daily_c, f0, f1)
    if flower.empty or flower["tmean_c"].notna().sum() < 0.8 * len(flower):
        return None
    row["flower_heat_days"] = int((flower["tmean_c"] > 20.0).sum())
    row["flower_dry_spell"] = base.longest_dry_spell(flower["precip_mm"].to_numpy(dtype=float))
    row["flower_tmean_c"] = float(flower["tmean_c"].mean())
    row["flower_precip_mm"] = float(flower["precip_mm"].sum())
    if soil_c is not None and not soil_c.empty:
        sm = soil_c[(soil_c["date"] >= f0) & (soil_c["date"] <= f1)]
        gs_sm = soil_c[(soil_c["date"] >= gs_start) & (soil_c["date"] <= gs_end)]
        row["soil_moist_flower"] = float(sm["soil_moisture_7_28"].mean()) if sm["soil_moisture_7_28"].notna().any() else np.nan
        row["soil_moist_gs"] = float(gs_sm["soil_moisture_7_28"].mean()) if gs_sm["soil_moisture_7_28"].notna().any() else np.nan
        row["soil_moist_surface_flower"] = float(sm["soil_moisture_0_7"].mean()) if sm["soil_moisture_0_7"].notna().any() else np.nan
    else:
        row["soil_moist_flower"] = np.nan
        row["soil_moist_gs"] = np.nan
        row["soil_moist_surface_flower"] = np.nan
    # Keep original cereal features when available so the upgrade is additive.
    if feat is not None and crop in {"winter_wheat", "spring_barley", "oats"}:
        for k, v in feat.items():
            row.setdefault(k, v)
    return row


def add_upgrade_anomalies(df: pd.DataFrame, train_end: int) -> pd.DataFrame:
    out = df.copy()
    train = out[out["year"] <= train_end]
    mapping = {
        "flower_heat_days": "flower_heat_anom",
        "flower_dry_spell": "flower_dry_spell_anom",
        "flower_tmean_c": "flower_tmean_anom",
        "flower_precip_mm": "flower_precip_anom",
        "soil_moist_flower": "soil_moist_flower_anom",
        "soil_moist_gs": "soil_moist_gs_anom",
        "spei3_gs": "spei3_gs_anom",
        "gdd_gs": "gdd_anom",
        "precip_spring_mm": "precip_spring_anom",
        "precip_may_jul_mm": "precip_may_jul_anom",
        "heat_days_gs": "heat_days_anom",
        "dry_spell_gs": "dry_spell_anom",
        "winter_tmean_c": "winter_tmean_anom",
    }
    present = [c for c in mapping if c in out.columns]
    county_clim = train.groupby(["crop", "county"])[present].mean()
    crop_clim = train.groupby("crop")[present].mean()
    for col in present:
        vals = []
        for rec in out.itertuples(index=False):
            key = (rec.crop, rec.county)
            if key in county_clim.index and pd.notna(county_clim.loc[key, col]):
                base_v = float(county_clim.loc[key, col])
            elif rec.crop in crop_clim.index and pd.notna(crop_clim.loc[rec.crop, col]):
                base_v = float(crop_clim.loc[rec.crop, col])
            else:
                base_v = 0.0
            raw = getattr(rec, col)
            vals.append(float(raw) - base_v if pd.notna(raw) else np.nan)
        out[mapping[col]] = vals
    return out


def feature_list(crop: str) -> list[str]:
    feats = UPGRADE_FEATURES_WINTER if crop in WINTER_CROPS or crop == "rape_total" else UPGRADE_FEATURES_SPRING
    return feats


def prepare_xy(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in features:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().any():
            out[col] = out[col].fillna(out[col].median() if out[col].notna().any() else 0.0)
    return out


def build_sweden_frame() -> pd.DataFrame:
    yields = pd.read_csv(REAL / "yields_county_year.csv", dtype={"county_code": str})
    extra_path = REAL / "yields_county_year_extra.csv"
    if extra_path.exists():
        extra = pd.read_csv(extra_path, dtype={"county_code": str})
        yields = pd.concat([yields, extra], ignore_index=True)
    daily = pd.read_csv(REAL / "climate_county_daily.csv", dtype={"county_code": str})
    daily["date"] = pd.to_datetime(daily["date"])
    soil = pd.read_csv(REAL / "soil_moisture_county_daily.csv", dtype={"county_code": str})
    soil["date"] = pd.to_datetime(soil["date"])
    soil_ctx = pd.read_csv(REAL / "soil_county.csv", dtype={"county_code": str})
    daily_by = {c: g.sort_values("date") for c, g in daily.groupby("county")}
    soil_by = {c: g.sort_values("date") for c, g in soil.groupby("county")}
    soil_map = soil_ctx.set_index("county")

    spei_by = {}
    for county, g in daily.groupby("county"):
        monthly = monthly_spei3(g)
        spei_by[county] = add_spei_z(monthly, SE_TRAIN_END)

    usable = yields[(~yields["uncertain"]) & yields["yield_kg_ha"].notna()].copy()
    # Extra crops: keep counties with official records only; require some history.
    rows = []
    for rec in usable.itertuples(index=False):
        daily_c = daily_by.get(rec.county)
        if daily_c is None:
            continue
        feat = features_upgrade(daily_c, soil_by.get(rec.county), rec.crop, int(rec.year))
        if feat is None:
            continue
        spei = spei_by[rec.county]
        # Growing-season SPEI-3: July for cereals/rape, August for potatoes, September for beet.
        spei_month = {"potatoes": "08", "sugar_beet": "09"}.get(rec.crop, "07")
        hit = spei[spei["month"] == f"{int(rec.year)}-{spei_month}"]
        feat["spei3_gs"] = float(hit["spei3"].iloc[0]) if not hit.empty and pd.notna(hit["spei3"].iloc[0]) else np.nan
        feat.update(
            {
                "county_code": rec.county_code,
                "county": rec.county,
                "crop": rec.crop,
                "year": int(rec.year),
                "yield_kg_ha": float(rec.yield_kg_ha),
                "latitude": base.COUNTY_LAT[rec.county],
                "soil_clay": float(soil_map.loc[rec.county, "clay_0_15"]) if rec.county in soil_map.index else np.nan,
                "soil_sand": float(soil_map.loc[rec.county, "sand_0_15"]) if rec.county in soil_map.index else np.nan,
                "soil_soc": float(soil_map.loc[rec.county, "soc_0_15"]) if rec.county in soil_map.index else np.nan,
                "country": "Sweden",
            }
        )
        rows.append(feat)
    df = pd.DataFrame(rows)
    # Drop extra-crop county series that never appear in the official record
    # and series too short to support the last-five-year baseline.
    keep = []
    for (crop, county), g in df.groupby(["crop", "county"]):
        if crop in {"winter_wheat", "spring_barley", "oats"} or len(g) >= 8:
            keep.append(g)
    df = pd.concat(keep, ignore_index=True) if keep else df
    df = base.add_county_train_mean(df, SE_TRAIN_END)
    df = base.add_last5(df)
    df = base.add_climate_anomalies(df, SE_TRAIN_END)
    df = add_upgrade_anomalies(df, SE_TRAIN_END)
    df.to_csv(REAL / "model_frame_upgrade_sweden.csv", index=False)
    log(f"Sweden upgrade frame {df.shape}")
    return df


def build_denmark_frame() -> pd.DataFrame:
    yields = pd.read_csv(DK / "yields_region_year.csv", dtype={"region_code": str})
    daily = pd.read_csv(DK / "climate_region_daily.csv", dtype={"region_code": str})
    daily["date"] = pd.to_datetime(daily["date"])
    soil = pd.read_csv(DK / "soil_moisture_region_daily.csv", dtype={"region_code": str})
    soil["date"] = pd.to_datetime(soil["date"])
    soil_ctx = pd.read_csv(DK / "soil_region.csv", dtype={"region_code": str})
    daily_by = {c: g.sort_values("date") for c, g in daily.groupby("region")}
    soil_by = {c: g.sort_values("date") for c, g in soil.groupby("region")}
    soil_map = soil_ctx.set_index("region")
    spei_by = {}
    for region, g in daily.groupby("region"):
        spei_by[region] = add_spei_z(monthly_spei3(g), DK_TRAIN_END)

    # Prefer winter rape only while DST published it; otherwise rape_total.
    rows = []
    for rec in yields.itertuples(index=False):
        if rec.crop == "winter_rape":
            continue
        daily_c = daily_by.get(rec.region)
        if daily_c is None:
            continue
        feat = features_upgrade(daily_c, soil_by.get(rec.region), rec.crop, int(rec.year))
        if feat is None:
            continue
        spei = spei_by[rec.region]
        spei_month = {"potatoes": "08", "sugar_beet": "09"}.get(rec.crop, "07")
        hit = spei[spei["month"] == f"{int(rec.year)}-{spei_month}"]
        feat["spei3_gs"] = float(hit["spei3"].iloc[0]) if not hit.empty and pd.notna(hit["spei3"].iloc[0]) else np.nan
        feat.update(
            {
                "county_code": rec.region_code,
                "county": rec.region,
                "crop": rec.crop,
                "year": int(rec.year),
                "yield_kg_ha": float(rec.yield_kg_ha),
                "latitude": DK_LAT[rec.region],
                "soil_clay": float(soil_map.loc[rec.region, "clay_0_15"]) if rec.region in soil_map.index else np.nan,
                "soil_sand": float(soil_map.loc[rec.region, "sand_0_15"]) if rec.region in soil_map.index else np.nan,
                "soil_soc": float(soil_map.loc[rec.region, "soc_0_15"]) if rec.region in soil_map.index else np.nan,
                "country": "Denmark",
                "crop_dst": rec.crop_dst,
                "source_table": rec.source_table,
            }
        )
        rows.append(feat)
    df = pd.DataFrame(rows)
    keep = []
    for (crop, county), g in df.groupby(["crop", "county"]):
        if len(g) >= 6:
            keep.append(g)
    df = pd.concat(keep, ignore_index=True) if keep else df
    df = base.add_county_train_mean(df, DK_TRAIN_END)
    df = base.add_last5(df)
    df = base.add_climate_anomalies(df, DK_TRAIN_END)
    df = add_upgrade_anomalies(df, DK_TRAIN_END)
    df.to_csv(DK / "model_frame.csv", index=False)
    log(f"Denmark frame {df.shape}")
    return df


def expanding_windows(country: str):
    if country == "Sweden":
        return [(1994, 1995, 1999), (1999, 2000, 2004)]
    return [(2012, 2013, 2014), (2014, 2015, 2016)]


def tune_xgb(train: pd.DataFrame, features: list[str], country: str) -> dict:
    candidates = [
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 300, "min_child_weight": 5, "reg_lambda": 5.0},
        {"max_depth": 2, "learning_rate": 0.06, "n_estimators": 400, "min_child_weight": 6, "reg_lambda": 8.0},
        {"max_depth": 3, "learning_rate": 0.08, "n_estimators": 250, "min_child_weight": 4, "reg_lambda": 3.0},
        {"max_depth": 4, "learning_rate": 0.04, "n_estimators": 350, "min_child_weight": 5, "reg_lambda": 6.0},
    ]
    best = (1e18, candidates[0])
    for params in candidates:
        maes = []
        for train_end, val_start, val_end in expanding_windows(country):
            tr = train[train["year"] <= train_end]
            va = train[(train["year"] >= val_start) & (train["year"] <= val_end)]
            if tr.empty or va.empty:
                continue
            trends = base.fit_trends(tr)
            tr = prepare_xy(base.apply_trend(tr, trends), features)
            va = prepare_xy(base.apply_trend(va, trends), features)
            model = XGBRegressor(
                **params, subsample=0.85, colsample_bytree=0.85,
                objective="reg:squarederror", random_state=7, n_jobs=2, tree_method="hist",
            )
            model.fit(tr[features], tr["anomaly_kg_ha"])
            pred = model.predict(va[features]) + va["trend_kg_ha"].to_numpy()
            maes.append(mean_absolute_error(va["yield_kg_ha"], pred))
        score = float(np.mean(maes)) if maes else 1e18
        if score < best[0]:
            best = (score, params)
    log(f"  tuned XGB CV MAE={best[0]:.1f} params={best[1]}")
    return best[1]


def fit_mean_and_quantiles(train: pd.DataFrame, features: list[str], params: dict):
    trends = base.fit_trends(train)
    tr = prepare_xy(base.apply_trend(train, trends), features)
    mean_model = XGBRegressor(
        **params, subsample=0.85, colsample_bytree=0.85,
        objective="reg:squarederror", random_state=7, n_jobs=2, tree_method="hist",
    )
    mean_model.fit(tr[features], tr["anomaly_kg_ha"])
    quantiles = {}
    for q in (0.1, 0.5, 0.9):
        qmodel = XGBRegressor(
            **params, subsample=0.85, colsample_bytree=0.85,
            objective="reg:quantileerror", quantile_alpha=q,
            random_state=7, n_jobs=2, tree_method="hist",
        )
        qmodel.fit(tr[features], tr["anomaly_kg_ha"])
        quantiles[q] = qmodel
    return {"trends": trends, "xgb": mean_model, "quantiles": quantiles, "features": features}


def predict_mean(bundle, df: pd.DataFrame) -> np.ndarray:
    features = bundle["features"]
    frame = prepare_xy(df, features)
    trend = np.array([base.trend_value(bundle["trends"], r.crop, r.county, int(r.year)) for r in frame.itertuples(index=False)])
    return bundle["xgb"].predict(frame[features]) + trend


def predict_quantile(bundle, df: pd.DataFrame, q: float) -> np.ndarray:
    features = bundle["features"]
    frame = prepare_xy(df, features)
    trend = np.array([base.trend_value(bundle["trends"], r.crop, r.county, int(r.year)) for r in frame.itertuples(index=False)])
    pred = bundle["quantiles"][q].predict(frame[features]) + trend
    return pred


def evaluate_country(frame: pd.DataFrame, country: str, train_end: int, test_span: tuple[int, int], crops: list[str]):
    comparison_rows = []
    test_pred_rows = []
    drought_rows = []
    interval_rows = []
    shap_frames = []
    bundles = {}
    best_params = {}
    test_start, test_end = test_span

    for crop in crops:
        cdf = frame[frame["crop"] == crop].copy()
        if cdf.empty:
            log(f"{country} {crop}: no official rows after filters")
            continue
        features = feature_list(crop)
        train = cdf[cdf["year"] <= train_end]
        test = cdf[(cdf["year"] >= test_start) & (cdf["year"] <= test_end)]
        if len(train) < 20 or test.empty:
            log(f"{country} {crop}: insufficient train/test n={len(train)}/{len(test)}")
            continue
        log(f"=== {country} {crop} train={len(train)} test={len(test)} counties={cdf.county.nunique()} ===")
        params = tune_xgb(train, features, country)
        best_params[crop] = params
        bundle = fit_mean_and_quantiles(train, features, params)
        bundles[crop] = bundle
        mean_test = float(test["yield_kg_ha"].mean())
        base_preds = base.baseline_predictions(train, test)
        xgb_pred = predict_mean(bundle, test)
        q10 = predict_quantile(bundle, test, 0.1)
        q50 = predict_quantile(bundle, test, 0.5)
        q90 = predict_quantile(bundle, test, 0.9)
        # Keep quantile order physically valid.
        q_lo = np.minimum(q10, q90)
        q_hi = np.maximum(q10, q90)
        all_preds = {**base_preds, "xgboost": xgb_pred, "xgboost_q50": q50}
        trends = bundle["trends"]
        test_tr = base.apply_trend(test, trends)
        for name, pred in all_preds.items():
            block = base.metrics_block(test["yield_kg_ha"], pred, mean_test)
            anom_true = test_tr["anomaly_kg_ha"].to_numpy()
            anom_pred = pred - test_tr["trend_kg_ha"].to_numpy()
            block.update(
                {
                    "country": country,
                    "crop": crop,
                    "model": name,
                    "split": f"test_{test_start}_{test_end}",
                    "anomaly_r2": float(r2_score(anom_true, anom_pred)),
                }
            )
            comparison_rows.append(block)
            log(f"  {name:14s} MAE={block['mae_kg_ha']:.1f} RMSE={block['rmse_kg_ha']:.1f}")

        covered = ((test["yield_kg_ha"].to_numpy() >= q_lo) & (test["yield_kg_ha"].to_numpy() <= q_hi)).mean()
        interval_rows.append(
            {
                "country": country,
                "crop": crop,
                "n": int(len(test)),
                "coverage_80": float(covered),
                "mean_width_kg_ha": float(np.mean(q_hi - q_lo)),
                "q50_mae": float(mean_absolute_error(test["yield_kg_ha"], q50)),
            }
        )

        for i, rec in enumerate(test.itertuples(index=False)):
            test_pred_rows.append(
                {
                    "country": country,
                    "crop": crop,
                    "county": rec.county,
                    "year": rec.year,
                    "actual_kg_ha": rec.yield_kg_ha,
                    "xgboost_kg_ha": xgb_pred[i],
                    "q10_kg_ha": q_lo[i],
                    "q50_kg_ha": q50[i],
                    "q90_kg_ha": q_hi[i],
                    "last5_ma_kg_ha": base_preds["last5_ma"][i],
                    "county_mean_kg_ha": base_preds["county_mean"][i],
                    "linear_trend_kg_ha": base_preds["linear_trend"][i],
                }
            )

        d2018 = test[test["year"] == 2018]
        if d2018.empty:
            d2018 = cdf[cdf["year"] == 2018]
        if not d2018.empty:
            p = predict_mean(bundle, d2018)
            p10 = predict_quantile(bundle, d2018, 0.1)
            p50 = predict_quantile(bundle, d2018, 0.5)
            p90 = predict_quantile(bundle, d2018, 0.9)
            b = base.baseline_predictions(train, d2018)
            for i, rec in enumerate(d2018.itertuples(index=False)):
                lo, hi = (min(p10[i], p90[i]), max(p10[i], p90[i]))
                drought_rows.append(
                    {
                        "country": country,
                        "crop": crop,
                        "county": rec.county,
                        "actual_kg_ha": rec.yield_kg_ha,
                        "xgb_kg_ha": p[i],
                        "q10_kg_ha": lo,
                        "q50_kg_ha": p50[i],
                        "q90_kg_ha": hi,
                        "last5_kg_ha": b["last5_ma"][i],
                        "inside_80": bool(lo <= rec.yield_kg_ha <= hi),
                        "below_q10": bool(rec.yield_kg_ha < lo),
                    }
                )

        shap_df, shap_vals = base.shap_table({"xgb": bundle["xgb"], "features": features}, prepare_xy(test, features), crop)
        shap_df["country"] = country
        shap_frames.append(shap_df)
        if country == "Sweden" and crop not in {"winter_wheat", "spring_barley", "oats"}:
            base.CROP_LABEL[crop] = CROP_LABEL[crop]
            base.plot_shap(crop, prepare_xy(test, features), shap_vals, features)

    return {
        "comparison": pd.DataFrame(comparison_rows),
        "test_preds": pd.DataFrame(test_pred_rows),
        "drought": pd.DataFrame(drought_rows),
        "intervals": pd.DataFrame(interval_rows),
        "shap": pd.concat(shap_frames, ignore_index=True) if shap_frames else pd.DataFrame(),
        "bundles": bundles,
        "params": best_params,
    }


def drought_summary(drought: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if drought.empty:
        return pd.DataFrame()
    for (country, crop), g in drought.groupby(["country", "crop"]):
        rows.append(
            {
                "country": country,
                "crop": crop,
                "n_counties": int(len(g)),
                "actual_mean": float(g["actual_kg_ha"].mean()),
                "xgb_mean": float(g["xgb_kg_ha"].mean()),
                "q10_mean": float(g["q10_kg_ha"].mean()),
                "q50_mean": float(g["q50_kg_ha"].mean()),
                "last5_mean": float(g["last5_kg_ha"].mean()),
                "xgb_mae": float(mean_absolute_error(g["actual_kg_ha"], g["xgb_kg_ha"])),
                "q10_mae": float(mean_absolute_error(g["actual_kg_ha"], g["q10_kg_ha"])),
                "q50_mae": float(mean_absolute_error(g["actual_kg_ha"], g["q50_kg_ha"])),
                "last5_mae": float(mean_absolute_error(g["actual_kg_ha"], g["last5_kg_ha"])),
                "coverage_80": float(g["inside_80"].mean()),
                "share_below_q10": float(g["below_q10"].mean()),
            }
        )
    return pd.DataFrame(rows)


def ablation_2018(original_drought: pd.DataFrame, upgraded_drought: pd.DataFrame) -> pd.DataFrame:
    rows = []
    orig = original_drought.copy()
    up = upgraded_drought[upgraded_drought["country"] == "Sweden"].copy() if not upgraded_drought.empty else pd.DataFrame()
    for crop in ["winter_wheat", "spring_barley", "oats"]:
        o = orig[orig["crop"] == crop]
        u = up[up["crop"] == crop] if not up.empty else pd.DataFrame()
        if o.empty:
            continue
        rows.append(
            {
                "crop": crop,
                "n_original": int(len(o)),
                "original_xgb_mae": float(mean_absolute_error(o["actual_kg_ha"], o["xgb_kg_ha"])),
                "original_last5_mae": float(mean_absolute_error(o["actual_kg_ha"], o["last5_kg_ha"])),
                "upgraded_n": int(len(u)) if not u.empty else 0,
                "upgraded_xgb_mae": float(mean_absolute_error(u["actual_kg_ha"], u["xgb_kg_ha"])) if not u.empty else np.nan,
                "upgraded_q10_mae": float(mean_absolute_error(u["actual_kg_ha"], u["q10_kg_ha"])) if not u.empty else np.nan,
                "upgraded_q50_mae": float(mean_absolute_error(u["actual_kg_ha"], u["q50_kg_ha"])) if not u.empty else np.nan,
                "upgraded_coverage_80": float(u["inside_80"].mean()) if not u.empty else np.nan,
                "drought_features_improved_mae": (
                    bool(mean_absolute_error(u["actual_kg_ha"], u["xgb_kg_ha"]) < mean_absolute_error(o["actual_kg_ha"], o["xgb_kg_ha"]))
                    if not u.empty else False
                ),
            }
        )
    return pd.DataFrame(rows)


def make_upgrade_figures(se_frame, dk_frame, comparison, drought_sum, intervals):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    plot_df = comparison[comparison["model"] == "xgboost"].copy()
    labels = [f"{r.country[:2]} {CROP_LABEL.get(r.crop, r.crop)}" for r in plot_df.itertuples()]
    ax.bar(range(len(plot_df)), plot_df["mae_pct_mean"], color=["#1f6f4a" if c == "Sweden" else "#1d4ed8" for c in plot_df["country"]])
    ax.set_xticks(range(len(plot_df)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Out-of-time XGBoost MAE (% of mean yield)")
    ax.set_title("Nordic upgraded models: Sweden 2005–2025, Denmark 2017–2025")
    fig.tight_layout()
    fig.savefig(FIG / "nordic_model_comparison.png", dpi=180)
    plt.close(fig)

    if not drought_sum.empty:
        fig, ax = plt.subplots(figsize=(8.8, 4.4))
        d = drought_sum[drought_sum["country"] == "Sweden"]
        x = np.arange(len(d))
        w = 0.25
        ax.bar(x - w, d["actual_mean"], w, label="Actual", color="#111827")
        ax.bar(x, d["xgb_mean"], w, label="Upgraded XGBoost", color="#1f6f4a")
        ax.bar(x + w, d["q10_mean"], w, label="Q10", color="#b45309")
        ax.set_xticks(x)
        ax.set_xticklabels([CROP_LABEL.get(c, c) for c in d["crop"]], rotation=20, ha="right")
        ax.set_ylabel("2018 mean yield (kg/ha)")
        ax.set_title("2018 drought: upgraded mean and lower quantile")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "drought_2018_upgrade.png", dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for crop, g in se_frame.groupby("crop"):
        s = g.groupby("year")["yield_kg_ha"].mean()
        ax.plot(s.index, s.values, label=CROP_LABEL.get(crop, crop), lw=1.8)
    ax.axvline(2018, color="#b45309", ls="--", lw=1)
    ax.set_title("Official SCB county yields, including extra crops where grown")
    ax.set_ylabel("Mean county yield (kg/ha)")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "eda_yield_trend_upgrade.png", dpi=180)
    plt.close(fig)


def run_upgrade() -> dict:
    # Preserve the just-reproduced original Swedish outputs. Do not overwrite
    # those copies if this upgrade module is rerun on already-upgraded files.
    original_cmp = OUT / "model_comparison.csv"
    already_upgraded = False
    if original_cmp.exists():
        probe = pd.read_csv(original_cmp, nrows=1)
        already_upgraded = "country" in probe.columns
    if not already_upgraded:
        for name in [
            "model_comparison.csv", "drought_2018_summary.csv", "drought_2018_backtest.csv",
            "headline_metrics.json", "test_predictions_2005_2025.csv", "forecast_2050_summary.csv",
            "shap_importance.csv",
        ]:
            src = OUT / name
            if src.exists():
                (OUT / f"sweden_original_{name}").write_bytes(src.read_bytes())

    se = build_sweden_frame()
    dk = build_denmark_frame()
    se_res = evaluate_country(se, "Sweden", SE_TRAIN_END, SE_TEST, SWEDEN_CROPS)
    dk_res = evaluate_country(dk, "Denmark", DK_TRAIN_END, DK_TEST, DENMARK_CROPS)

    comparison = pd.concat([se_res["comparison"], dk_res["comparison"]], ignore_index=True)
    comparison.to_csv(OUT / "model_comparison.csv", index=False)
    test_preds = pd.concat([se_res["test_preds"], dk_res["test_preds"]], ignore_index=True)
    test_preds.to_csv(OUT / "test_predictions.csv", index=False)
    drought = pd.concat([se_res["drought"], dk_res["drought"]], ignore_index=True)
    drought.to_csv(OUT / "drought_2018_backtest.csv", index=False)
    dsum = drought_summary(drought)
    dsum.to_csv(OUT / "drought_2018_summary.csv", index=False)
    intervals = pd.concat([se_res["intervals"], dk_res["intervals"]], ignore_index=True)
    intervals.to_csv(OUT / "quantile_interval_coverage.csv", index=False)
    shap = pd.concat([se_res["shap"], dk_res["shap"]], ignore_index=True)
    shap.to_csv(OUT / "shap_importance.csv", index=False)

    original_drought = pd.read_csv(OUT / "sweden_original_drought_2018_backtest.csv")
    ablation = ablation_2018(original_drought, drought)
    ablation.to_csv(OUT / "drought_2018_ablation.csv", index=False)

    make_upgrade_figures(se, dk, comparison, dsum, intervals)

    headline = {
        "sweden_train_end": SE_TRAIN_END,
        "sweden_test": list(SE_TEST),
        "denmark_train_end": DK_TRAIN_END,
        "denmark_test": list(DK_TEST),
        "n_sweden_rows": int(len(se)),
        "n_denmark_rows": int(len(dk)),
        "comparison": comparison.to_dict(orient="records"),
        "drought_2018": dsum.to_dict(orient="records"),
        "quantile_coverage": intervals.to_dict(orient="records"),
        "drought_ablation": ablation.to_dict(orient="records"),
        "sweden_crops_counties": {
            crop: sorted(se.loc[se["crop"] == crop, "county"].unique().tolist())
            for crop in SWEDEN_CROPS if crop in set(se["crop"])
        },
        "denmark_crops_regions": {
            crop: sorted(dk.loc[dk["crop"] == crop, "county"].unique().tolist())
            for crop in DENMARK_CROPS if crop in set(dk["crop"])
        },
        "xgb_params": {"Sweden": se_res["params"], "Denmark": dk_res["params"]},
        "notes": {
            "original_sweden_preserved": "outputs/sweden_original_model_comparison.csv",
            "denmark_split_reason": "Statistics Denmark regional harvests begin in 2006, so the Swedish 2004 cutoff cannot be reused.",
            "quantile": "XGBoost quantile regression at 0.1/0.5/0.9 on the yield anomaly, then trend added back.",
            "spei": "SPEI-3 is a Thornthwaite water-balance z-score fitted on the training period, not the Vicente-Serrano log-logistic SPEI.",
        },
    }
    (OUT / "headline_metrics.json").write_text(json.dumps(headline, indent=2, ensure_ascii=False))
    json.dump(headline["xgb_params"], open(MODELS / "xgb_params_upgrade.json", "w"), indent=2)
    log("upgrade DONE")
    return headline


if __name__ == "__main__":
    run_upgrade()
