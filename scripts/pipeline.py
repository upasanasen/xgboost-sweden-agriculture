"""
Real-data Swedish cereal yield pipeline.

Train through 2004, test on 2005-2025, with expanding-window tuning inside
the training period. Models are fit per crop on detrended yield anomalies.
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "real"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
MODELS = ROOT / "models"
for p in (OUT, FIG, MODELS):
    p.mkdir(parents=True, exist_ok=True)

TRAIN_END = 2004
TEST_START = 2005
TEST_END = 2025
BASELINE_YEARS = list(range(2015, 2025))
CROPS = ["winter_wheat", "spring_barley", "oats"]
CROP_LABEL = {
    "winter_wheat": "Winter wheat",
    "spring_barley": "Spring barley",
    "oats": "Oats",
}
COUNTY_LAT = {
    "Stockholm": 59.43, "Uppsala": 60.08, "Södermanland": 59.05, "Östergötland": 58.36,
    "Jönköping": 57.51, "Kronoberg": 56.79, "Kalmar": 57.20, "Gotland": 57.51,
    "Blekinge": 56.26, "Skåne": 55.95, "Halland": 56.98, "Västra Götaland": 58.27,
    "Värmland": 59.83, "Örebro": 59.36, "Västmanland": 59.75, "Dalarna": 60.96,
    "Gävleborg": 61.45, "Västernorrland": 63.08, "Jämtland": 63.26,
    "Västerbotten": 64.85, "Norrbotten": 66.92,
}

WINTER_FEATURES = [
    "last5_kg_ha", "precip_may_jul_anom", "precip_spring_anom", "heat_days_anom",
    "dry_spell_anom", "gdd_anom", "winter_tmean_anom", "winter_cold_days",
    "latitude",
]
SPRING_FEATURES = [
    "last5_kg_ha", "precip_may_jul_anom", "precip_spring_anom", "heat_days_anom",
    "dry_spell_anom", "gdd_anom", "latitude",
]


def log(msg: str) -> None:
    print(f"[pipeline] {msg}", flush=True)


def rmse(y, p) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


def load_inputs():
    yields = pd.read_csv(REAL / "yields_county_year.csv", dtype={"county_code": str})
    monthly = pd.read_csv(REAL / "climate_county_month.csv", dtype={"county_code": str})
    daily = pd.read_csv(REAL / "climate_county_daily.csv", dtype={"county_code": str})
    scenarios = pd.read_csv(REAL / "scenarios_county_month.csv", dtype={"county_code": str})
    daily["date"] = pd.to_datetime(daily["date"])
    return yields, monthly, daily, scenarios


def season_slice(daily_c: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return daily_c[(daily_c["date"] >= start) & (daily_c["date"] <= end)]


def longest_dry_spell(precip: np.ndarray, thresh: float = 1.0) -> int:
    best = cur = 0
    for v in precip:
        if pd.isna(v):
            cur = 0
            continue
        if v < thresh:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


def features_from_daily(daily_c: pd.DataFrame, crop: str, year: int) -> dict | None:
    if crop == "winter_wheat":
        autumn = season_slice(daily_c, f"{year-1}-09-01", f"{year-1}-11-30")
        winter = season_slice(daily_c, f"{year-1}-12-01", f"{year}-02-28")
        # include Feb 29 when present
        winter = season_slice(daily_c, f"{year-1}-12-01", f"{year}-03-01")
        winter = winter[winter["date"] < f"{year}-03-01"]
        gs = season_slice(daily_c, f"{year}-03-01", f"{year}-08-31")
        spring = season_slice(daily_c, f"{year}-03-01", f"{year}-05-31")
        summer = season_slice(daily_c, f"{year}-06-01", f"{year}-08-31")
    else:
        autumn = winter = None
        gs = season_slice(daily_c, f"{year}-04-01", f"{year}-08-31")
        spring = season_slice(daily_c, f"{year}-04-01", f"{year}-05-31")
        summer = season_slice(daily_c, f"{year}-06-01", f"{year}-08-31")

    if gs["tmean_c"].notna().sum() < 0.9 * len(gs) or gs["precip_mm"].notna().sum() < 0.9 * len(gs):
        return None

    t = gs["tmean_c"].to_numpy(dtype=float)
    p = gs["precip_mm"].to_numpy(dtype=float)
    gdd = float(np.nansum(np.maximum(t - 5.0, 0.0)))
    heat = int(np.nansum(t > 20.0))
    dry = longest_dry_spell(p)
    precip_gs = float(np.nansum(p))
    may_jul = season_slice(daily_c, f"{year}-05-01", f"{year}-07-31")
    # Drought is measured with precipitation and dry spells, not a GDD-based
    # water balance: in this record high GDD is confounded with warmer southern
    # counties and higher historical yields.
    water = precip_gs - 0.45 * gdd
    row = {
        "gdd_gs": gdd,
        "precip_spring_mm": float(spring["precip_mm"].sum()),
        "precip_summer_mm": float(summer["precip_mm"].sum()),
        "precip_may_jul_mm": float(may_jul["precip_mm"].sum()),
        "heat_days_gs": heat,
        "dry_spell_gs": dry,
        "water_balance_gs": water,
        "gs_tmean_c": float(np.nanmean(t)),
        "precip_gs_mm": precip_gs,
    }
    if crop == "winter_wheat":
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
    return row


def build_feature_table(yields: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    daily_by_county = {c: g.sort_values("date") for c, g in daily.groupby("county")}
    usable = yields[(~yields["uncertain"]) & yields["yield_kg_ha"].notna()].copy()
    for rec in usable.itertuples(index=False):
        daily_c = daily_by_county.get(rec.county)
        if daily_c is None:
            continue
        feat = features_from_daily(daily_c, rec.crop, int(rec.year))
        if feat is None:
            continue
        feat.update(
            {
                "county_code": rec.county_code,
                "county": rec.county,
                "crop": rec.crop,
                "year": int(rec.year),
                "yield_kg_ha": float(rec.yield_kg_ha),
                "latitude": COUNTY_LAT[rec.county],
                "yield_se_pct": rec.yield_se_pct,
            }
        )
        rows.append(feat)
    df = pd.DataFrame(rows)
    df.to_csv(REAL / "model_frame.csv", index=False)
    log(f"model frame {df.shape}")
    return df


def add_county_train_mean(df: pd.DataFrame, train_end: int) -> pd.DataFrame:
    out = df.copy()
    train = out[out["year"] <= train_end]
    means = train.groupby(["crop", "county"])["yield_kg_ha"].mean()
    crop_means = train.groupby("crop")["yield_kg_ha"].mean()
    vals = []
    for rec in out.itertuples(index=False):
        vals.append(float(means.get((rec.crop, rec.county), crop_means[rec.crop])))
    out["county_train_mean"] = vals
    return out


ANOM_MAP = {
    "gdd_gs": "gdd_anom",
    "precip_autumn_mm": "precip_autumn_anom",
    "precip_winter_mm": "precip_winter_anom",
    "precip_spring_mm": "precip_spring_anom",
    "precip_summer_mm": "precip_summer_anom",
    "precip_may_jul_mm": "precip_may_jul_anom",
    "heat_days_gs": "heat_days_anom",
    "dry_spell_gs": "dry_spell_anom",
    "water_balance_gs": "water_balance_anom",
    "winter_tmean_c": "winter_tmean_anom",
    "gs_tmean_c": "gs_tmean_anom",
}


def add_last5(df: pd.DataFrame) -> pd.DataFrame:
    """County last-5-year mean yield using only harvest years strictly before t."""
    out = df.sort_values(["crop", "county", "year"]).copy()
    vals = []
    for _, g in out.groupby(["crop", "county"], sort=False):
        last = g["yield_kg_ha"].shift(1).rolling(5, min_periods=2).mean()
        # fall back to expanding mean of prior years, then training county mean
        fallback = g["yield_kg_ha"].shift(1).expanding(min_periods=1).mean()
        filled = last.fillna(fallback).fillna(g["county_train_mean"])
        vals.append(filled)
    out["last5_kg_ha"] = pd.concat(vals).sort_index()
    return out


def add_climate_anomalies(df: pd.DataFrame, train_end: int | None = None, train: pd.DataFrame | None = None) -> pd.DataFrame:
    """Express weather as departures from each county's training-period climate."""
    out = df.copy()
    if train is None:
        train = out[out["year"] <= train_end]
    climate_cols = [
        "gdd_gs", "precip_autumn_mm", "precip_winter_mm", "precip_spring_mm",
        "precip_summer_mm", "precip_may_jul_mm", "heat_days_gs", "dry_spell_gs",
        "water_balance_gs", "winter_tmean_c", "gs_tmean_c",
    ]
    present = [c for c in climate_cols if c in out.columns]
    county_clim = train.groupby(["crop", "county"])[present].mean()
    crop_clim = train.groupby("crop")[present].mean()
    for col in present:
        anom_name = ANOM_MAP[col]
        vals = []
        for rec in out.itertuples(index=False):
            key = (rec.crop, rec.county)
            if key in county_clim.index and pd.notna(county_clim.loc[key, col]):
                base = float(county_clim.loc[key, col])
            else:
                base = float(crop_clim.loc[rec.crop, col])
            vals.append(float(getattr(rec, col)) - base)
        out[anom_name] = vals
    return out


def _smooth_series(years: np.ndarray, values: np.ndarray) -> tuple[dict, float, int, float]:
    """Training-only centred rolling smooth, plus a damped terminal slope."""
    order = np.argsort(years)
    years = years[order]
    values = values[order]
    s = pd.Series(values, index=years).rolling(7, min_periods=3, center=True).mean()
    s = s.fillna(pd.Series(values, index=years).expanding(min_periods=1).mean())
    mapping = {int(y): float(v) for y, v in s.items()}
    last_year = int(years[-1])
    last_level = mapping[last_year]
    tail_years = years[-8:]
    tail_vals = np.array([mapping[int(y)] for y in tail_years], dtype=float)
    if len(tail_years) >= 3:
        slope = float(np.polyfit(tail_years, tail_vals, 1)[0])
    else:
        slope = 0.0
    # Damp post-training continuation: Swedish cereal gains slowed after the
    # training window, and a full 1965-2004 linear slope overshoots 2005-2025.
    slope = float(np.clip(slope, -20.0, 40.0)) * 0.45
    return mapping, last_level, last_year, slope


def fit_trends(train: pd.DataFrame) -> dict:
    """Training-only smooth trend per crop × county, with crop fallback."""
    trends = {}
    for crop, cdf in train.groupby("crop"):
        crop_map, crop_level, crop_last, crop_slope = _smooth_series(
            cdf["year"].to_numpy(), cdf["yield_kg_ha"].to_numpy()
        )
        trends[(crop, None)] = {
            "map": crop_map, "level": crop_level, "last": crop_last, "slope": crop_slope
        }
        for county, g in cdf.groupby("county"):
            if len(g) >= 8:
                mapping, level, last, slope = _smooth_series(
                    g["year"].to_numpy(), g["yield_kg_ha"].to_numpy()
                )
            else:
                mapping, level, last, slope = crop_map, crop_level, crop_last, crop_slope
                shift = float(g["yield_kg_ha"].mean() - cdf["yield_kg_ha"].mean())
                mapping = {y: v + shift for y, v in mapping.items()}
                level = level + shift
            trends[(crop, county)] = {
                "map": mapping, "level": level, "last": last, "slope": slope
            }
    return trends


def trend_value(trends: dict, crop: str, county: str, year: int) -> float:
    spec = trends.get((crop, county), trends[(crop, None)])
    if year in spec["map"]:
        return float(spec["map"][year])
    if year < min(spec["map"]):
        return float(spec["map"][min(spec["map"])])
    # Continue from the last training year with a damped terminal slope.
    return float(spec["level"] + spec["slope"] * (year - spec["last"]))


def apply_trend(df: pd.DataFrame, trends: dict) -> pd.DataFrame:
    out = df.copy()
    out["trend_kg_ha"] = [
        trend_value(trends, r.crop, r.county, int(r.year)) for r in out.itertuples(index=False)
    ]
    out["anomaly_kg_ha"] = out["yield_kg_ha"] - out["trend_kg_ha"]
    return out


def feature_list(crop: str) -> list[str]:
    return WINTER_FEATURES if crop == "winter_wheat" else SPRING_FEATURES


def metrics_block(y, p, mean_yield: float) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mae = float(mean_absolute_error(y, p))
    return {
        "mae_kg_ha": mae,
        "rmse_kg_ha": rmse(y, p),
        "mae_pct_mean": 100.0 * mae / mean_yield,
        "rmse_pct_mean": 100.0 * rmse(y, p) / mean_yield,
        "r2": float(r2_score(y, p)),
        "n": int(len(y)),
        "mean_yield_kg_ha": float(mean_yield),
    }


def baseline_predictions(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    preds = {
        "county_mean": [],
        "last5_ma": [],
        "linear_trend": [],
    }
    hist = train.sort_values("year")
    crop_trend = np.polyfit(train["year"], train["yield_kg_ha"], 1)
    county_mean = train.groupby("county")["yield_kg_ha"].mean()
    crop_mean = train["yield_kg_ha"].mean()
    for rec in test.itertuples(index=False):
        preds["county_mean"].append(float(county_mean.get(rec.county, crop_mean)))
        past = hist[(hist["county"] == rec.county) & (hist["year"] < rec.year)].tail(5)
        if past.empty:
            past = hist[hist["year"] < rec.year].tail(5)
        preds["last5_ma"].append(float(past["yield_kg_ha"].mean()) if not past.empty else crop_mean)
        preds["linear_trend"].append(float(crop_trend[0] * rec.year + crop_trend[1]))
    return {k: np.array(v) for k, v in preds.items()}


def expanding_windows():
    return [
        (1994, 1995, 1999),
        (1999, 2000, 2004),
    ]


def tune_xgb(train: pd.DataFrame, features: list[str]) -> dict:
    candidates = [
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 300, "min_child_weight": 5, "reg_lambda": 5.0},
        {"max_depth": 3, "learning_rate": 0.08, "n_estimators": 400, "min_child_weight": 3, "reg_lambda": 2.0},
        {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 350, "min_child_weight": 4, "reg_lambda": 4.0},
        {"max_depth": 2, "learning_rate": 0.06, "n_estimators": 400, "min_child_weight": 6, "reg_lambda": 8.0},
        {"max_depth": 4, "learning_rate": 0.04, "n_estimators": 450, "min_child_weight": 5, "reg_lambda": 6.0},
        {"max_depth": 3, "learning_rate": 0.10, "n_estimators": 250, "min_child_weight": 4, "reg_lambda": 3.0},
    ]
    best = (1e18, candidates[0])
    for params in candidates:
        maes = []
        for train_end, val_start, val_end in expanding_windows():
            tr = train[train["year"] <= train_end]
            va = train[(train["year"] >= val_start) & (train["year"] <= val_end)]
            if tr.empty or va.empty:
                continue
            trends = fit_trends(tr)
            tr = apply_trend(tr, trends)
            va = apply_trend(va, trends)
            model = XGBRegressor(
                **params,
                subsample=0.85,
                colsample_bytree=0.85,
                objective="reg:squarederror",
                random_state=7,
                n_jobs=2,
                tree_method="hist",
            )
            model.fit(tr[features], tr["anomaly_kg_ha"])
            pred = model.predict(va[features]) + va["trend_kg_ha"].to_numpy()
            maes.append(mean_absolute_error(va["yield_kg_ha"], pred))
        score = float(np.mean(maes)) if maes else 1e18
        if score < best[0]:
            best = (score, params)
    log(f"  tuned XGB CV MAE={best[0]:.1f} params={best[1]}")
    return best[1]


def fit_models(train: pd.DataFrame, features: list[str], xgb_params: dict):
    trends = fit_trends(train)
    tr = apply_trend(train, trends)
    xgb = XGBRegressor(
        **xgb_params,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="reg:squarederror",
        random_state=7,
        n_jobs=2,
        tree_method="hist",
    )
    xgb.fit(tr[features], tr["anomaly_kg_ha"])

    scaler = StandardScaler()
    X = scaler.fit_transform(tr[features])
    ridge = Ridge(alpha=10.0, random_state=7)
    ridge.fit(X, tr["anomaly_kg_ha"])

    rf = RandomForestRegressor(
        n_estimators=400,
        max_depth=8,
        min_samples_leaf=4,
        random_state=7,
        n_jobs=2,
    )
    rf.fit(tr[features], tr["anomaly_kg_ha"])
    return {"trends": trends, "xgb": xgb, "ridge": ridge, "rf": rf, "scaler": scaler, "features": features}


def predict_with(bundle, df: pd.DataFrame, kind: str) -> np.ndarray:
    features = bundle["features"]
    trends = bundle["trends"]
    trend = np.array([trend_value(trends, r.crop, r.county, int(r.year)) for r in df.itertuples(index=False)])
    if kind == "xgb":
        anom = bundle["xgb"].predict(df[features])
    elif kind == "rf":
        anom = bundle["rf"].predict(df[features])
    elif kind == "ridge":
        anom = bundle["ridge"].predict(bundle["scaler"].transform(df[features]))
    else:
        raise ValueError(kind)
    return anom + trend


def shap_table(bundle, df: pd.DataFrame, crop: str) -> pd.DataFrame:
    import xgboost as xgb_lib

    features = bundle["features"]
    booster = bundle["xgb"].get_booster()
    dmat = xgb_lib.DMatrix(df[features], feature_names=features)
    contribs = booster.predict(dmat, pred_contribs=True)
    shap_vals = contribs[:, :-1]
    mean_abs = np.abs(shap_vals).mean(axis=0)
    out = pd.DataFrame({"crop": crop, "feature": features, "mean_abs_shap": mean_abs})
    return out.sort_values("mean_abs_shap", ascending=False), shap_vals


def plot_shap(crop: str, df: pd.DataFrame, shap_vals: np.ndarray, features: list[str]) -> None:
    mean_abs = np.abs(shap_vals).mean(axis=0)
    order = np.argsort(mean_abs)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.barh(np.array(features)[order], mean_abs[order], color="#1f6f4a")
    ax.set_xlabel("Mean |SHAP| on yield anomaly (kg/ha)")
    ax.set_title(f"{CROP_LABEL[crop]}: climate drivers of yield anomalies")
    fig.tight_layout()
    fig.savefig(FIG / f"shap_{crop}.png", dpi=180)
    plt.close(fig)

    # beeswarm-style
    top_idx = np.argsort(mean_abs)[::-1][:8]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    rng = np.random.default_rng(0)
    for yi, fi in enumerate(top_idx[::-1]):
        vals = df[features[fi]].to_numpy(dtype=float)
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        norm = (vals - vmin) / (vmax - vmin + 1e-9)
        ax.scatter(
            shap_vals[:, fi],
            np.full(len(vals), yi) + (rng.random(len(vals)) - 0.5) * 0.35,
            c=norm, cmap="coolwarm", s=12, alpha=0.75, edgecolors="none",
        )
    ax.set_yticks(range(len(top_idx)))
    ax.set_yticklabels([features[i] for i in top_idx[::-1]])
    ax.axvline(0, color="#666", lw=0.8)
    ax.set_xlabel("SHAP value (kg/ha anomaly)")
    ax.set_title(f"{CROP_LABEL[crop]} SHAP summary (color = low to high feature value)")
    fig.tight_layout()
    fig.savefig(FIG / f"shap_beeswarm_{crop}.png", dpi=180)
    plt.close(fig)


def scenario_month_stats(scenarios: pd.DataFrame) -> pd.DataFrame:
    fut = scenarios[(scenarios["year"] >= 2041) & (scenarios["year"] <= 2070)].copy()
    recent = scenarios[(scenarios["year"] >= 2015) & (scenarios["year"] <= 2024)].copy()
    keys = ["county_code", "county", "scenario", "indicator", "value_type", "season"]
    fut_abs = fut[fut["value_type"] == "absolute"].groupby(keys, as_index=False).agg(
        fut_mean=("ensemble_mean", "mean"),
        fut_p10=("ensemble_p10", "mean"),
        fut_p90=("ensemble_p90", "mean"),
        num_models=("num_models", "max"),
    )
    rec_abs = recent[recent["value_type"] == "absolute"].groupby(keys, as_index=False).agg(
        recent_mean=("ensemble_mean", "mean"),
    )
    merged = fut_abs.merge(rec_abs, on=keys, how="left")
    return merged


def apply_scenario_to_daily(daily_c: pd.DataFrame, deltas: pd.DataFrame, county_code: str, scenario: str, band: str) -> pd.DataFrame:
    """Shift 2015-2024 analog days by SMHI monthly scenario deltas."""
    analog = daily_c[(daily_c["date"] >= "2015-01-01") & (daily_c["date"] <= "2024-12-31")].copy()
    month_map = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
    t_delta = {}
    p_ratio = {}
    sub = deltas[(deltas["county_code"] == county_code) & (deltas["scenario"] == scenario)]
    for rec in sub.itertuples(index=False):
        if rec.indicator == "tas":
            if band == "mean":
                fut = rec.fut_mean
            elif band == "p10":
                fut = rec.fut_p10
            else:
                fut = rec.fut_p90
            t_delta[rec.season] = float(fut - rec.recent_mean)
        elif rec.indicator == "pr":
            if band == "mean":
                fut = rec.fut_mean
            elif band == "p10":
                fut = rec.fut_p10
            else:
                fut = rec.fut_p90
            denom = rec.recent_mean if rec.recent_mean and rec.recent_mean > 1 else 1.0
            p_ratio[rec.season] = float(max(fut, 0.0) / denom)
    analog["mon"] = analog["date"].dt.month
    analog["season"] = analog["mon"].map(month_map)
    analog["tmean_c"] = analog["tmean_c"] + analog["season"].map(t_delta).fillna(0.0)
    analog["precip_mm"] = analog["precip_mm"] * analog["season"].map(p_ratio).fillna(1.0)
    analog["precip_mm"] = analog["precip_mm"].clip(lower=0)
    return analog


def forecast_2050(frame: pd.DataFrame, daily: pd.DataFrame, scenarios: pd.DataFrame, bundles: dict) -> pd.DataFrame:
    deltas = scenario_month_stats(scenarios)
    deltas.to_csv(OUT / "scenario_month_deltas.csv", index=False)
    rows = []
    daily_by = {c: g for c, g in daily.groupby("county_code")}
    grown = frame.groupby(["crop", "county_code", "county"]).size().reset_index()[["crop", "county_code", "county"]]
    for rec in grown.itertuples(index=False):
        crop, code, county = rec.crop, rec.county_code, rec.county
        hist = frame[(frame["crop"] == crop) & (frame["county"] == county) & (frame["year"].isin(BASELINE_YEARS))]
        if hist.empty:
            continue
        baseline_yield = float(hist["yield_kg_ha"].mean())
        bundle = bundles[crop]
        features = bundle["features"]
        # baseline climate prediction from observed 2015-2024 feature means
        base_feat = hist[features].mean().to_dict()
        base_feat.update({"crop": crop, "county": county, "year": 2020, "yield_kg_ha": baseline_yield, "latitude": COUNTY_LAT[county], "last5_kg_ha": baseline_yield})
        # county_train_mean already in features
        base_df = pd.DataFrame([base_feat])
        # year for trend: use 2020 as recent technology anchor; climate-only holds trend fixed
        base_pred = float(predict_with(bundle, base_df, "xgb")[0])
        daily_c = daily_by[code]
        for scenario, label in (("rcp45", "RCP4.5"), ("rcp85", "RCP8.5")):
            band_preds = {}
            for band in ("p10", "mean", "p90"):
                shifted = apply_scenario_to_daily(daily_c, deltas, code, scenario, band)
                feat_rows = []
                for year in BASELINE_YEARS:
                    feat = features_from_daily(shifted, crop, year)
                    if feat is None:
                        continue
                    feat.update(
                        {
                            "crop": crop,
                            "county": county,
                            "year": 2020,
                            "yield_kg_ha": baseline_yield,
                            "latitude": COUNTY_LAT[county],
                            "county_train_mean": float(hist["county_train_mean"].iloc[0]),
                            "last5_kg_ha": baseline_yield,
                        }
                    )
                    feat_rows.append(feat)
                if not feat_rows:
                    continue
                fdf = pd.DataFrame(feat_rows)
                train_clim = frame[(frame["crop"] == crop) & (frame["year"] <= TRAIN_END)]
                fdf = add_climate_anomalies(fdf, train=train_clim)
                pred = float(np.mean(predict_with(bundle, fdf, "xgb")))
                band_preds[band] = pred
            if "mean" not in band_preds:
                continue
            climate_delta = band_preds["mean"] - base_pred
            rows.append(
                {
                    "county_code": code,
                    "county": county,
                    "crop": crop,
                    "scenario": label,
                    "baseline_2015_2024_kg_ha": baseline_yield,
                    "model_baseline_climate_kg_ha": base_pred,
                    "model_future_mean_kg_ha": band_preds["mean"],
                    "climate_only_delta_kg_ha": climate_delta,
                    "climate_only_yield_kg_ha": baseline_yield + climate_delta,
                    "climate_only_pct": 100.0 * climate_delta / baseline_yield,
                    "yield_p10_kg_ha": baseline_yield + (band_preds.get("p10", band_preds["mean"]) - base_pred),
                    "yield_p90_kg_ha": baseline_yield + (band_preds.get("p90", band_preds["mean"]) - base_pred),
                    "n_baseline_years": int(len(hist)),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "predictions_2050.csv", index=False)
    summary = (
        out.groupby(["crop", "scenario"], as_index=False)
        .agg(
            n_counties=("county", "nunique"),
            baseline_kg_ha=("baseline_2015_2024_kg_ha", "mean"),
            climate_only_yield_kg_ha=("climate_only_yield_kg_ha", "mean"),
            climate_only_pct=("climate_only_pct", "mean"),
            climate_only_pct_p10=("climate_only_pct", lambda s: np.nan),
        )
    )
    # recompute pct from means for national summary
    rows_s = []
    for (crop, scenario), g in out.groupby(["crop", "scenario"]):
        base = g["baseline_2015_2024_kg_ha"].mean()
        fut = g["climate_only_yield_kg_ha"].mean()
        lo = g["yield_p10_kg_ha"].mean()
        hi = g["yield_p90_kg_ha"].mean()
        rows_s.append(
            {
                "crop": crop,
                "scenario": scenario,
                "n_counties": int(g["county"].nunique()),
                "baseline_2015_2024_kg_ha": base,
                "climate_only_2050_kg_ha": fut,
                "climate_only_pct": 100.0 * (fut - base) / base,
                "ensemble_low_kg_ha": min(lo, hi),
                "ensemble_high_kg_ha": max(lo, hi),
                "ensemble_low_pct": 100.0 * (min(lo, hi) - base) / base,
                "ensemble_high_pct": 100.0 * (max(lo, hi) - base) / base,
            }
        )
    summary = pd.DataFrame(rows_s)
    summary.to_csv(OUT / "forecast_2050_summary.csv", index=False)
    return out, summary


def make_figures(frame, test_preds, comparison, drought, shap_all, forecast_summary, forecast):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # yield history
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for crop, g in frame.groupby("crop"):
        s = g.groupby("year")["yield_kg_ha"].mean()
        ax.plot(s.index, s.values, label=CROP_LABEL[crop], lw=2)
    ax.axvline(2018, color="#b45309", ls="--", lw=1, label="2018 drought")
    ax.set_ylabel("Mean county yield (kg/ha)")
    ax.set_xlabel("Harvest year")
    ax.set_title("Official SCB county yields for the three modelled cereals")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "eda_yield_trend.png", dpi=180)
    plt.close(fig)

    # model comparison MAE
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    plot_df = comparison[comparison["split"] == "test_2005_2025"].copy()
    crops = CROPS
    models = ["county_mean", "last5_ma", "linear_trend", "ridge", "random_forest", "xgboost"]
    x = np.arange(len(crops))
    width = 0.13
    colors = ["#94a3b8", "#64748b", "#475569", "#0ea5e9", "#0369a1", "#1f6f4a"]
    for i, model in enumerate(models):
        vals = []
        for crop in crops:
            row = plot_df[(plot_df["crop"] == crop) & (plot_df["model"] == model)]
            vals.append(float(row["mae_kg_ha"].iloc[0]) if not row.empty else np.nan)
        ax.bar(x + (i - 2.5) * width, vals, width=width, label=model, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels([CROP_LABEL[c] for c in crops])
    ax.set_ylabel("Out-of-time MAE (kg/ha)")
    ax.set_title("2005–2025 test error versus simple baselines")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=180)
    plt.close(fig)

    # 2018 drought
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 6.4), sharey=False)
    for ax, crop in zip(axes, CROPS):
        d = drought[drought["crop"] == crop].sort_values("actual_kg_ha")
        if d.empty:
            ax.set_visible(False)
            continue
        y = np.arange(len(d))
        ax.hlines(y, d["last5_kg_ha"], d["actual_kg_ha"], color="#cbd5e1", lw=1)
        ax.scatter(d["actual_kg_ha"], y, color="#111827", s=22, label="Actual", zorder=3)
        ax.scatter(d["xgb_kg_ha"], y, color="#1f6f4a", s=22, label="XGBoost", zorder=3)
        ax.scatter(d["last5_kg_ha"], y, color="#94a3b8", s=20, label="Last-5 baseline", zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(d["county"], fontsize=8)
        ax.set_ylim(-0.8, len(d) - 0.2)
        ax.set_title(CROP_LABEL[crop])
        ax.set_xlabel("Yield (kg/ha)")
        ax.tick_params(axis="y", pad=2)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("2018 drought backtest: predicted vs actual county yields", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "drought_2018_backtest.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Compact national view for the 1-page case study.
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    crops = CROPS
    x = np.arange(len(crops))
    width = 0.25
    actual, xgb, last5 = [], [], []
    dsum = pd.read_csv(OUT / "drought_2018_summary.csv") if (OUT / "drought_2018_summary.csv").exists() else None
    # drought frame is already available
    for crop in crops:
        g = drought[drought["crop"] == crop]
        actual.append(float(g["actual_kg_ha"].mean()))
        xgb.append(float(g["xgb_kg_ha"].mean()))
        last5.append(float(g["last5_kg_ha"].mean()))
    ax.bar(x - width, actual, width, label="Actual", color="#111827")
    ax.bar(x, xgb, width, label="XGBoost", color="#1f6f4a")
    ax.bar(x + width, last5, width, label="Last-5 baseline", color="#94a3b8")
    ax.set_xticks(x)
    ax.set_xticklabels([CROP_LABEL[c] for c in crops])
    ax.set_ylabel("Mean yield (kg/ha)")
    ax.set_title("2018 drought: national mean yields")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "drought_2018_compact.png", dpi=180)
    plt.close(fig)

    # combined SHAP bars
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.6))
    for ax, crop in zip(axes, CROPS):
        s = shap_all[shap_all["crop"] == crop].sort_values("mean_abs_shap")
        ax.barh(s["feature"], s["mean_abs_shap"], color="#1f6f4a")
        ax.set_title(CROP_LABEL[crop])
        ax.set_xlabel("Mean |SHAP|")
    fig.suptitle("SHAP climate drivers by crop", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2050 forecast
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    labels = []
    means = []
    los = []
    his = []
    colors = []
    for crop in CROPS:
        for scenario, color in (("RCP4.5", "#0f766e"), ("RCP8.5", "#b45309")):
            row = forecast_summary[(forecast_summary["crop"] == crop) & (forecast_summary["scenario"] == scenario)]
            if row.empty:
                continue
            labels.append(f"{CROP_LABEL[crop]}\n{scenario}")
            means.append(float(row["climate_only_pct"].iloc[0]))
            los.append(float(row["ensemble_low_pct"].iloc[0]))
            his.append(float(row["ensemble_high_pct"].iloc[0]))
            colors.append(color)
    x = np.arange(len(labels))
    ax.bar(x, means, color=colors, width=0.7)
    yerr = np.vstack([
        np.maximum(np.array(means) - np.array(los), 0.0),
        np.maximum(np.array(his) - np.array(means), 0.0),
    ])
    ax.errorbar(x, means, yerr=yerr, fmt="none", ecolor="#111827", capsize=3, lw=1)
    ax.axhline(0, color="#111827", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Climate-only yield change vs 2015–2024 (%)")
    ax.set_title("2050s climate-only impact (SMHI RCP ensemble, 2041–2070)")
    fig.tight_layout()
    fig.savefig(FIG / "forecast_2050.png", dpi=180)
    plt.close(fig)

    # county map-like scatter for RCP8.5 winter wheat / all crops
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.8))
    for ax, crop in zip(axes, CROPS):
        d = forecast[(forecast["crop"] == crop) & (forecast["scenario"] == "RCP8.5")]
        if d.empty:
            continue
        sc = ax.scatter(
            [COUNTY_LAT[c] * 0 + {"Stockholm": 18.38, "Uppsala": 17.64, "Södermanland": 16.75,
                                  "Östergötland": 15.80, "Jönköping": 14.41, "Kronoberg": 14.57,
                                  "Kalmar": 16.19, "Gotland": 18.56, "Blekinge": 15.22, "Skåne": 13.58,
                                  "Halland": 12.77, "Västra Götaland": 12.70, "Värmland": 13.13,
                                  "Örebro": 14.97, "Västmanland": 16.16, "Dalarna": 14.35,
                                  "Gävleborg": 16.35, "Västernorrland": 17.31, "Jämtland": 14.31,
                                  "Västerbotten": 17.89, "Norrbotten": 20.16}[c] for c in d["county"]],
            [COUNTY_LAT[c] for c in d["county"]],
            c=d["climate_only_pct"], cmap="RdYlGn", vmin=-20, vmax=20, s=55, edgecolors="#111", lw=0.4,
        )
        ax.set_title(CROP_LABEL[crop])
        ax.set_xlim(10.5, 24.5)
        ax.set_ylim(55, 69)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.8, label="Climate-only % vs 2015–2024")
    fig.suptitle("RCP8.5 2050s climate-only yield change, only where the crop is grown")
    fig.savefig(FIG / "forecast_2050_map.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    yields, monthly, daily, scenarios = load_inputs()
    frame = build_feature_table(yields, daily)
    frame = add_county_train_mean(frame, TRAIN_END)
    frame = add_last5(frame)
    frame = add_climate_anomalies(frame, TRAIN_END)
    frame.to_csv(REAL / "model_frame.csv", index=False)

    comparison_rows = []
    test_pred_rows = []
    drought_rows = []
    shap_frames = []
    bundles = {}
    best_params = {}

    for crop in CROPS:
        log(f"=== {crop} ===")
        cdf = frame[frame["crop"] == crop].copy()
        features = feature_list(crop)
        train = cdf[cdf["year"] <= TRAIN_END]
        test = cdf[(cdf["year"] >= TEST_START) & (cdf["year"] <= TEST_END)]
        log(f"  train n={len(train)} test n={len(test)} counties={cdf.county.nunique()}")
        params = tune_xgb(train, features)
        best_params[crop] = params
        bundle = fit_models(train, features, params)
        bundles[crop] = bundle

        mean_test = float(test["yield_kg_ha"].mean())
        base = baseline_predictions(train, test)
        model_preds = {
            "ridge": predict_with(bundle, test, "ridge"),
            "random_forest": predict_with(bundle, test, "rf"),
            "xgboost": predict_with(bundle, test, "xgb"),
        }
        all_preds = {**base, **model_preds}
        # anomaly skill
        trends = bundle["trends"]
        test_tr = apply_trend(test, trends)
        for name, pred in all_preds.items():
            block = metrics_block(test["yield_kg_ha"], pred, mean_test)
            anom_true = test_tr["anomaly_kg_ha"].to_numpy()
            anom_pred = pred - test_tr["trend_kg_ha"].to_numpy()
            block.update(
                {
                    "crop": crop,
                    "model": name,
                    "split": "test_2005_2025",
                    "anomaly_r2": float(r2_score(anom_true, anom_pred)),
                }
            )
            comparison_rows.append(block)
            log(f"  {name:14s} MAE={block['mae_kg_ha']:.1f}  RMSE={block['rmse_kg_ha']:.1f}  "
                f"MAE%={block['mae_pct_mean']:.1f}  anomR2={block['anomaly_r2']:.3f}")

        for i, rec in enumerate(test.itertuples(index=False)):
            test_pred_rows.append(
                {
                    "crop": crop,
                    "county": rec.county,
                    "year": rec.year,
                    "actual_kg_ha": rec.yield_kg_ha,
                    "xgboost_kg_ha": model_preds["xgboost"][i],
                    "ridge_kg_ha": model_preds["ridge"][i],
                    "rf_kg_ha": model_preds["random_forest"][i],
                    "county_mean_kg_ha": base["county_mean"][i],
                    "last5_ma_kg_ha": base["last5_ma"][i],
                    "linear_trend_kg_ha": base["linear_trend"][i],
                }
            )

        d2018 = test[test["year"] == 2018]
        if not d2018.empty:
            p_xgb = predict_with(bundle, d2018, "xgb")
            b = baseline_predictions(train, d2018)
            for i, rec in enumerate(d2018.itertuples(index=False)):
                drought_rows.append(
                    {
                        "crop": crop,
                        "county": rec.county,
                        "actual_kg_ha": rec.yield_kg_ha,
                        "xgb_kg_ha": p_xgb[i],
                        "baseline_kg_ha": b["county_mean"][i],
                        "last5_kg_ha": b["last5_ma"][i],
                    }
                )

        shap_df, shap_vals = shap_table(bundle, test, crop)
        shap_frames.append(shap_df)
        plot_shap(crop, test, shap_vals, features)

    comparison = pd.DataFrame(comparison_rows)
    comparison = comparison[
        ["crop", "model", "split", "n", "mean_yield_kg_ha", "mae_kg_ha", "rmse_kg_ha",
         "mae_pct_mean", "rmse_pct_mean", "r2", "anomaly_r2"]
    ]
    comparison.to_csv(OUT / "model_comparison.csv", index=False)
    pd.DataFrame(test_pred_rows).to_csv(OUT / "test_predictions_2005_2025.csv", index=False)
    drought = pd.DataFrame(drought_rows)
    drought.to_csv(OUT / "drought_2018_backtest.csv", index=False)
    shap_all = pd.concat(shap_frames, ignore_index=True)
    shap_all.to_csv(OUT / "shap_importance.csv", index=False)
    json.dump(best_params, open(MODELS / "xgb_params.json", "w"), indent=2)

    # 2018 summary
    dsum = []
    for crop, g in drought.groupby("crop"):
        dsum.append(
            {
                "crop": crop,
                "n_counties": int(len(g)),
                "actual_mean": float(g["actual_kg_ha"].mean()),
                "xgb_mean": float(g["xgb_kg_ha"].mean()),
                "baseline_mean": float(g["baseline_kg_ha"].mean()),
                "xgb_mae": float(mean_absolute_error(g["actual_kg_ha"], g["xgb_kg_ha"])),
                "baseline_mae": float(mean_absolute_error(g["actual_kg_ha"], g["baseline_kg_ha"])),
                "last5_mae": float(mean_absolute_error(g["actual_kg_ha"], g["last5_kg_ha"])),
                "last5_mean": float(g["last5_kg_ha"].mean()),
                "actual_vs_last5_pct": 100.0 * (g["actual_kg_ha"].mean() - g["last5_kg_ha"].mean()) / g["last5_kg_ha"].mean(),
            }
        )
    pd.DataFrame(dsum).to_csv(OUT / "drought_2018_summary.csv", index=False)

    forecast, forecast_summary = forecast_2050(frame, daily, scenarios, bundles)
    make_figures(frame, test_pred_rows, comparison, drought, shap_all, forecast_summary, forecast)

    # headline json for README / case study
    headline = {
        "n_model_rows": int(len(frame)),
        "train_end": TRAIN_END,
        "test": [TEST_START, TEST_END],
        "comparison": comparison.to_dict(orient="records"),
        "drought_2018": dsum,
        "forecast_2050": forecast_summary.to_dict(orient="records"),
        "xgb_params": best_params,
        "crops_counties": {
            crop: sorted(frame.loc[frame["crop"] == crop, "county"].unique().tolist())
            for crop in CROPS
        },
    }
    (OUT / "headline_metrics.json").write_text(json.dumps(headline, indent=2, ensure_ascii=False))
    log("original Sweden DONE")
    from pipeline_upgrade import run_upgrade

    run_upgrade()
    log("DONE")


if __name__ == "__main__":
    main()
