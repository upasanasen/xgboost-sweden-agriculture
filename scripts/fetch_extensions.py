"""
Fetch Phase 1–2 extensions: extra SCB crops, ERA5-Land soil moisture,
SoilGrids county/region soil context, Statistics Denmark harvests, and
DMI quality-controlled daily weather.

Every series written here is downloaded from the cited official or
documented open endpoint. Missing official values stay missing.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "real"
RAW = REAL / "raw"
DK = REAL / "denmark"
RAW.mkdir(parents=True, exist_ok=True)
DK.mkdir(parents=True, exist_ok=True)

SCB_URL = "https://api.scb.se/OV0104/v1/doris/en/ssd/START/JO/JO0601/SkordarL2"
ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"
SOILGRIDS_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"
STATBANK_DATA = "https://api.statbank.dk/v1/data"
DMI_STATIONS = "https://opendataapi.dmi.dk/v2/climateData/collections/station/items"
DMI_VALUES = "https://opendataapi.dmi.dk/v2/climateData/collections/stationValue/items"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "xgboost-sweden-agriculture/3.0 (research; official open data)"})

EXTRA_CROPS = {
    "150": "potatoes",
    "170": "sugar_beet",
    "180": "winter_rape",
}
EXTRA_CROP_SV = {
    "potatoes": "matpotatis",
    "sugar_beet": "sockerbetor",
    "winter_rape": "höstraps",
}
# SCB table potatoes (matpotatis) is the official potato series used here.
# Starch potatoes (code 160) are a separate SCB crop and are not mixed in.

MODERN_COUNTIES = {
    "01": "Stockholm", "03": "Uppsala", "04": "Södermanland", "05": "Östergötland",
    "06": "Jönköping", "07": "Kronoberg", "08": "Kalmar", "09": "Gotland",
    "10": "Blekinge", "12": "Skåne", "13": "Halland", "14": "Västra Götaland",
    "17": "Värmland", "18": "Örebro", "19": "Västmanland", "20": "Dalarna",
    "21": "Gävleborg", "22": "Västernorrland", "23": "Jämtland",
    "24": "Västerbotten", "25": "Norrbotten",
}
PREDECESSORS = {
    "11": "Kristianstad", "122": "Malmöhus", "141": "Göteborg och Bohus",
    "15": "Älvsborg", "16": "Skaraborg",
}
MERGE_GROUPS = {"12": ["11", "122"], "14": ["141", "15", "16"]}
ALL_SE_REGIONS = list(MODERN_COUNTIES) + list(PREDECESSORS)

COUNTY_CENTROIDS = {
    "01": (59.43, 18.38), "03": (60.08, 17.64), "04": (59.05, 16.75),
    "05": (58.36, 15.80), "06": (57.51, 14.41), "07": (56.79, 14.57),
    "08": (57.20, 16.19), "09": (57.51, 18.56), "10": (56.26, 15.22),
    "12": (55.95, 13.58), "13": (56.98, 12.77), "14": (58.27, 12.70),
    "17": (59.83, 13.13), "18": (59.36, 14.97), "19": (59.75, 16.16),
    "20": (60.96, 14.35), "21": (61.45, 16.35), "22": (63.08, 17.31),
    "23": (63.26, 14.31), "24": (64.85, 17.89), "25": (66.92, 20.16),
}

# Non-overlapping Danish agricultural areas used by Statistics Denmark.
# Parent regions that are split into provinces are not modelled separately.
DK_AREAS = {
    "15": {"name": "Nordsjaelland", "label": "Copenhagen and North Zealand", "lat": 55.85, "lon": 12.30},
    "04": {"name": "Bornholm", "label": "Bornholm", "lat": 55.13, "lon": 14.91},
    "085": {"name": "Sjaelland", "label": "Region Sjælland", "lat": 55.40, "lon": 11.70},
    "07": {"name": "Fyn", "label": "Funen", "lat": 55.33, "lon": 10.40},
    "08": {"name": "Sydjylland", "label": "South Jutland", "lat": 55.30, "lon": 9.20},
    "09": {"name": "Ostjylland", "label": "East Jutland", "lat": 56.20, "lon": 10.00},
    "10": {"name": "Vestjylland", "label": "West Jutland", "lat": 56.20, "lon": 8.70},
    "081": {"name": "Nordjylland", "label": "North Jutland", "lat": 57.20, "lon": 9.90},
}
DK_AREA_BY_LABEL = {
    "Provinces Byen København, Københavns omegn and Nordsjælland": "15",
    "Province Bornholm": "04",
    "Region Sjælland": "085",
    "Province Fyn": "07",
    "Province Sydjylland": "08",
    "Province Østjylland": "09",
    "Province Vestjylland": "10",
    "Region Nordjylland": "081",
}

# HST77 2006-2024 crop codes. Oats in HST77 include mixed grains.
DK_HST77_CROPS = {
    "H110": "winter_wheat",
    "H160": "spring_barley",
    "H170": "oats",
    "H210": "winter_rape",
    "H200": "rape_total",
    "H513": "potatoes",
    "H520": "sugar_beet",
}
DK_HST88_CROPS = {
    "C1111": "winter_wheat",
    "C1320": "spring_barley",
    "C1410": "oats",
    "I1110": "rape_total",
}
DK_GROV88_CROPS = {
    "R1100": "potatoes",
    "R2000": "sugar_beet",
}


def log(msg: str) -> None:
    print(f"[fetch-ext] {msg}", flush=True)


def parse_number(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", ".")
    if text in {"", "..", ".", "...", "-", "nan", "None", "NaN"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def get_json(url: str, params: dict | None = None, retries: int = 5, timeout: int = 120) -> Any:
    last = None
    for i in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code == 404:
                raise FileNotFoundError(url)
            if r.status_code == 429:
                wait = 20 * (i + 1)
                log(f"rate limited; sleeping {wait}s")
                time.sleep(wait)
                last = RuntimeError("429 Too Many Requests")
                continue
            r.raise_for_status()
            return r.json()
        except FileNotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (2 ** i))
    raise RuntimeError(f"GET failed {url}: {last}")


def post_json(url: str, payload: dict, retries: int = 5, timeout: int = 120) -> Any:
    last = None
    for i in range(retries):
        try:
            r = SESSION.post(url, json=payload, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (2 ** i))
    raise RuntimeError(f"POST failed {url}: {last}")


def post_text(url: str, payload: dict, retries: int = 5, timeout: int = 120) -> str:
    last = None
    for i in range(retries):
        try:
            r = SESSION.post(url, json=payload, timeout=timeout)
            r.raise_for_status()
            return r.text
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (2 ** i))
    raise RuntimeError(f"POST failed {url}: {last}")


# ---------------------------------------------------------------------------
# Extra Swedish crops
# ---------------------------------------------------------------------------

def fetch_scb_extra_yields(force: bool = False) -> pd.DataFrame:
    out = REAL / "yields_raw_scb_extra.csv"
    if out.exists() and not force:
        log(f"cached {out.name}")
        return pd.read_csv(out, dtype={"region_code": str, "crop_code": str})

    rows: list[dict] = []
    for start in range(1965, 2026, 10):
        years = [str(y) for y in range(start, min(start + 10, 2026))]
        body = {
            "query": [
                {"code": "Region", "selection": {"filter": "item", "values": ALL_SE_REGIONS}},
                {"code": "Groda", "selection": {"filter": "item", "values": list(EXTRA_CROPS)}},
                {
                    "code": "ContentsCode",
                    "selection": {"filter": "item", "values": ["000004K0", "000005GF", "000005G3", "000005GG"]},
                },
                {"code": "Tid", "selection": {"filter": "item", "values": years}},
            ],
            "response": {"format": "json"},
        }
        log(f"SCB extra crops {years[0]}-{years[-1]}")
        payload = post_json(SCB_URL, body)
        for entry in payload["data"]:
            region, crop, year = entry["key"]
            vals = entry["values"]
            rows.append(
                {
                    "region_code": region,
                    "crop_code": crop,
                    "crop": EXTRA_CROPS[crop],
                    "year": int(year),
                    "yield_kg_ha": parse_number(vals[0]),
                    "yield_se": parse_number(vals[1]),
                    "production_tonnes": parse_number(vals[2]),
                    "production_se": parse_number(vals[3]),
                    "source": "SCB SkordarL2",
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    log(f"wrote {len(df)} extra-crop raw yield rows")
    return df


def harmonize_extra_yields(raw: pd.DataFrame) -> pd.DataFrame:
    """Same predecessor-merge rules as the original three cereals."""
    raw = raw.copy()
    raw["region_code"] = raw["region_code"].astype(str)
    records = []
    notes = []
    for crop, crop_df in raw.groupby("crop"):
        for year, ydf in crop_df.groupby("year"):
            by_region = {r.region_code: r for r in ydf.itertuples(index=False)}
            for code, name in MODERN_COUNTIES.items():
                rec = by_region.get(code)
                used_predecessors = False
                method = "official_modern_county"
                yield_kg = parse_number(rec.yield_kg_ha) if rec is not None else None
                yield_se = parse_number(rec.yield_se) if rec is not None else None
                production = parse_number(rec.production_tonnes) if rec is not None else None
                production_se = parse_number(rec.production_se) if rec is not None else None
                if yield_kg is None and code in MERGE_GROUPS:
                    parts = []
                    for pred in MERGE_GROUPS[code]:
                        p = by_region.get(pred)
                        p_yield = parse_number(p.yield_kg_ha) if p is not None else None
                        if p is None or p_yield is None:
                            continue
                        p_prod = parse_number(p.production_tonnes)
                        area = None
                        if p_prod is not None and p_yield > 0:
                            area = 1000.0 * p_prod / p_yield
                        parts.append((p, area, p_yield, p_prod))
                    if parts:
                        used_predecessors = True
                        if all(area is not None and area > 0 for _, area, _, _ in parts):
                            total_prod = sum(p_prod for _, _, _, p_prod in parts)
                            total_area = sum(area for _, area, _, _ in parts)
                            yield_kg = 1000.0 * total_prod / total_area
                            production = total_prod
                            method = (
                                "production_weighted_predecessor_merge"
                                if len(parts) == len(MERGE_GROUPS[code])
                                else "production_weighted_partial_predecessor_merge"
                            )
                        else:
                            yield_kg = float(sum(p_yield for _, _, p_yield, _ in parts) / len(parts))
                            method = "unweighted_predecessor_mean"
                        ses = [parse_number(p.yield_se) for p, _, _, _ in parts]
                        ses = [s for s in ses if s is not None]
                        yield_se = float(sum(ses) / len(ses)) if ses else None
                        notes.append(
                            {
                                "county_code": code,
                                "county": name,
                                "crop": crop,
                                "year": int(year),
                                "method": method,
                                "n_predecessors": len(parts),
                            }
                        )
                if yield_kg is None:
                    continue
                uncertain = False
                se_flag = "se_unavailable"
                rel_pct = None
                se_unit = None
                if yield_se is not None:
                    if yield_se <= 30:
                        rel_pct = yield_se
                        se_unit = "percent"
                    else:
                        rel_pct = 100.0 * yield_se / yield_kg
                        se_unit = "kg_ha"
                    if rel_pct >= 15:
                        uncertain = True
                        se_flag = "high_se"
                    else:
                        se_flag = "ok"
                records.append(
                    {
                        "county_code": code,
                        "county": name,
                        "crop": crop,
                        "crop_sv": EXTRA_CROP_SV[crop],
                        "year": int(year),
                        "yield_kg_ha": round(float(yield_kg), 3),
                        "yield_se": yield_se,
                        "yield_se_unit": se_unit,
                        "yield_se_pct": rel_pct,
                        "production_tonnes": production,
                        "production_se": production_se,
                        "uncertain": uncertain,
                        "se_flag": se_flag,
                        "aggregation_method": method,
                        "used_predecessors": used_predecessors,
                        "source": rec.source if rec is not None else "SCB SkordarL2 predecessor merge",
                    }
                )
    out = pd.DataFrame(records).sort_values(["crop", "county_code", "year"])
    out.to_csv(REAL / "yields_county_year_extra.csv", index=False)
    pd.DataFrame(notes).to_csv(REAL / "yield_aggregation_log_extra.csv", index=False)
    coverage = (
        out.groupby(["crop", "county"])["year"]
        .agg(["min", "max", "count"])
        .reset_index()
        .rename(columns={"min": "first_year", "max": "last_year", "count": "n_years"})
    )
    coverage.to_csv(REAL / "crop_county_coverage_extra.csv", index=False)
    log(f"harmonized extra yields: {len(out)} county-crop-year rows")
    return out


# ---------------------------------------------------------------------------
# ERA5-Land soil moisture
# ---------------------------------------------------------------------------

def fetch_era5_soil_point(lat: float, lon: float, cache: Path, start: str, end: str, tz: str, force: bool) -> pd.DataFrame:
    if cache.exists() and not force:
        return pd.read_csv(cache)
    url = (
        f"{ERA5_URL}?latitude={lat}&longitude={lon}"
        f"&start_date={start}&end_date={end}"
        "&daily=soil_moisture_0_to_7cm_mean,soil_moisture_7_to_28cm_mean"
        f"&timezone={tz}&models=era5_land"
    )
    payload = get_json(url, timeout=180)
    daily = payload["daily"]
    df = pd.DataFrame(
        {
            "date": daily["time"],
            "soil_moisture_0_7": daily["soil_moisture_0_to_7cm_mean"],
            "soil_moisture_7_28": daily["soil_moisture_7_to_28cm_mean"],
        }
    )
    df.to_csv(cache, index=False)
    time.sleep(2.5)
    return df


def fetch_sweden_soil_moisture(force: bool = False) -> pd.DataFrame:
    out = REAL / "soil_moisture_county_daily.csv"
    if out.exists() and not force:
        log(f"cached {out.name}")
        return pd.read_csv(out, dtype={"county_code": str})
    rows = []
    for code, name in MODERN_COUNTIES.items():
        lat, lon = COUNTY_CENTROIDS[code]
        log(f"ERA5-Land soil moisture {name}")
        df = fetch_era5_soil_point(
            lat, lon, RAW / f"era5_soil_{code}.csv", "1964-01-01", "2025-12-31",
            "Europe%2FStockholm", force,
        )
        df["county_code"] = code
        df["county"] = name
        df["source"] = "ERA5-Land via Open-Meteo archive"
        rows.append(df)
    out_df = pd.concat(rows, ignore_index=True)
    out_df.to_csv(out, index=False)
    log(f"wrote soil moisture {out_df.shape}")
    return out_df


def fetch_denmark_soil_moisture(force: bool = False) -> pd.DataFrame:
    out = DK / "soil_moisture_region_daily.csv"
    if out.exists() and not force:
        log(f"cached {out.name}")
        return pd.read_csv(out, dtype={"region_code": str})
    rows = []
    for code, spec in DK_AREAS.items():
        log(f"ERA5-Land soil moisture Denmark {spec['name']}")
        df = fetch_era5_soil_point(
            spec["lat"], spec["lon"], RAW / f"era5_soil_dk_{code}.csv",
            "2005-01-01", "2025-12-31", "Europe%2FCopenhagen", force,
        )
        df["region_code"] = code
        df["region"] = spec["name"]
        df["source"] = "ERA5-Land via Open-Meteo archive"
        rows.append(df)
    out_df = pd.concat(rows, ignore_index=True)
    out_df.to_csv(out, index=False)
    return out_df


# ---------------------------------------------------------------------------
# SoilGrids county / region context
# ---------------------------------------------------------------------------

def _soilgrids_point(lat: float, lon: float) -> dict:
    cache = RAW / f"soilgrids_{lat:.4f}_{lon:.4f}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    params = [
        ("lon", f"{lon:.4f}"),
        ("lat", f"{lat:.4f}"),
        ("property", "clay"),
        ("property", "sand"),
        ("property", "silt"),
        ("property", "soc"),
        ("depth", "0-5cm"),
        ("depth", "5-15cm"),
        ("value", "mean"),
    ]
    last = None
    for i in range(8):
        try:
            r = SESSION.get(SOILGRIDS_URL, params=params, timeout=90)
            if r.status_code == 429:
                wait = 20 * (i + 1)
                log(f"SoilGrids rate limited; sleeping {wait}s")
                time.sleep(wait)
                last = RuntimeError("429 Too Many Requests")
                continue
            r.raise_for_status()
            payload = r.json()
            vals = {}
            for layer in payload["properties"]["layers"]:
                name = layer["name"]
                factor = float(layer["unit_measure"]["d_factor"])
                depth_vals = []
                for depth in layer["depths"]:
                    mean = depth["values"].get("mean")
                    if mean is not None:
                        depth_vals.append(float(mean) / factor)
                if depth_vals:
                    vals[name] = sum(depth_vals) / len(depth_vals)
            cache.write_text(json.dumps(vals))
            # SoilGrids fair-use guidance is about 5 calls per minute.
            time.sleep(13)
            return vals
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"SoilGrids failed for {lat},{lon}: {last}")


def fetch_soil_context(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    se_path = REAL / "soil_county.csv"
    dk_path = DK / "soil_region.csv"
    if se_path.exists() and dk_path.exists() and not force:
        log("cached soil context")
        return (
            pd.read_csv(se_path, dtype={"county_code": str}),
            pd.read_csv(dk_path, dtype={"region_code": str}),
        )

    se_rows = []
    for code, name in MODERN_COUNTIES.items():
        lat, lon = COUNTY_CENTROIDS[code]
        log(f"SoilGrids {name}")
        samples = []
        for dlat, dlon in ((0.0, 0.0), (0.15, 0.15), (-0.15, -0.10)):
            samples.append(_soilgrids_point(lat + dlat, lon + dlon))
        row = {"county_code": code, "county": name, "n_points": len(samples),
               "source": "ISRIC SoilGrids 2.0 REST, 0-15 cm mean of 0-5 and 5-15 cm"}
        for key in ("clay", "sand", "silt", "soc"):
            vals = [s[key] for s in samples if key in s]
            row[f"{key}_0_15"] = float(sum(vals) / len(vals)) if vals else None
        se_rows.append(row)
    se = pd.DataFrame(se_rows)
    se.to_csv(se_path, index=False)

    dk_rows = []
    for code, spec in DK_AREAS.items():
        log(f"SoilGrids Denmark {spec['name']}")
        samples = []
        for dlat, dlon in ((0.0, 0.0), (0.12, 0.12), (-0.12, -0.08)):
            samples.append(_soilgrids_point(spec["lat"] + dlat, spec["lon"] + dlon))
        row = {"region_code": code, "region": spec["name"], "n_points": len(samples),
               "source": "ISRIC SoilGrids 2.0 REST, 0-15 cm mean of 0-5 and 5-15 cm"}
        for key in ("clay", "sand", "silt", "soc"):
            vals = [s[key] for s in samples if key in s]
            row[f"{key}_0_15"] = float(sum(vals) / len(vals)) if vals else None
        dk_rows.append(row)
    dk = pd.DataFrame(dk_rows)
    dk.to_csv(dk_path, index=False)
    return se, dk


# ---------------------------------------------------------------------------
# Statistics Denmark
# ---------------------------------------------------------------------------

def _statbank_csv(table: str, variables: list[dict]) -> pd.DataFrame:
    text = post_text(STATBANK_DATA, {"table": table, "format": "CSV", "lang": "en", "variables": variables})
    return pd.read_csv(io.StringIO(text.lstrip("\ufeff")), delimiter=";")


def fetch_denmark_yields(force: bool = False) -> pd.DataFrame:
    out = DK / "yields_region_year.csv"
    raw_path = DK / "yields_raw_statbank.csv"
    if out.exists() and raw_path.exists() and not force:
        # Re-harmonize from the cached official extract so suppression rules stay current.
        raw = pd.read_csv(raw_path)
        return _harmonize_denmark_yields(raw, out)

    frames = []
    hst77 = _statbank_csv(
        "HST77",
        [
            {"code": "OMRÅDE", "values": ["*"]},
            {"code": "AFGRØDE", "values": list(DK_HST77_CROPS)},
            {"code": "MÆNGDE4", "values": ["010", "020", "030"]},
            {"code": "Tid", "values": [str(y) for y in range(2006, 2025)]},
        ],
    )
    hst77["table"] = "HST77"
    frames.append(hst77)

    hst88 = _statbank_csv(
        "HST88",
        [
            {"code": "LANDSDEL", "values": ["*"]},
            {"code": "AFGRØDE", "values": list(DK_HST88_CROPS)},
            {"code": "MÆNGDE4", "values": ["005", "020", "030"]},
            {"code": "Tid", "values": ["2025", "2026"]},
        ],
    )
    hst88 = hst88.rename(columns={"LANDSDEL": "OMRÅDE"})
    hst88["table"] = "HST88"
    frames.append(hst88)

    grov88 = _statbank_csv(
        "GROV88",
        [
            {"code": "LANDSDEL", "values": ["*"]},
            {"code": "AFGRØDE", "values": list(DK_GROV88_CROPS)},
            {"code": "MÆNGDE4", "values": ["005", "020", "030"]},
            {"code": "Tid", "values": ["2025"]},
        ],
    )
    grov88 = grov88.rename(columns={"LANDSDEL": "OMRÅDE"})
    grov88["table"] = "GROV88"
    frames.append(grov88)

    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(raw_path, index=False)
    return _harmonize_denmark_yields(raw, out)


def _harmonize_denmark_yields(raw: pd.DataFrame, out: Path) -> pd.DataFrame:
    crop_map = {}
    crop_map.update({
        "Winter wheat": "winter_wheat",
        "Spring barley": "spring_barley",
        "Oats, mixed grains and other grains": "oats",
        "Winter rape": "winter_rape",
        "RAPE, TOTAL": "rape_total",
        "Potatoes for human consumption": "potatoes",
        "Beets for sugar production": "sugar_beet",
        "Winter wheat and spelt": "winter_wheat",
        "Oats": "oats",
        "RAPE AND TURNIP RAPE SEEDS, TOTAL": "rape_total",
        "1.1.1 Potatoes for fresh consumption": "potatoes",
        "1.2 Sugar beet": "sugar_beet",
    })

    records = []
    grouped = raw.groupby(["OMRÅDE", "AFGRØDE", "TID", "table"], dropna=False)
    for (area, crop_label, year, table), g in grouped:
        code = DK_AREA_BY_LABEL.get(area)
        if code is None:
            continue
        crop = crop_map.get(crop_label)
        if crop is None:
            continue
        yield_hkg = None
        area_val = None
        production = None
        for rec in g.itertuples(index=False):
            unit = str(rec.MÆNGDE4)
            val = parse_number(rec.INDHOLD)
            if "Average yield" in unit:
                yield_hkg = val
            elif "Area" in unit:
                area_val = val
            elif "Production" in unit:
                production = val
        if yield_hkg is None:
            continue
        # DST uses 0 as the suppressed/no-cultivation code. Keep a row only when
        # official area or production shows the crop was grown. HST77 area is
        # published in 1,000 ha, so a tiny area can round to 0.0; positive
        # production is then the cultivation flag.
        grown = (production is not None and production > 0) or (area_val is not None and area_val > 0)
        if not grown or yield_hkg <= 0:
            continue
        records.append(
            {
                "region_code": code,
                "region": DK_AREAS[code]["name"],
                "region_label": DK_AREAS[code]["label"],
                "crop": crop,
                "crop_dst": crop_label,
                "year": int(year),
                "yield_hkg_ha": yield_hkg,
                "yield_kg_ha": yield_hkg * 100.0,
                "area_published": area_val,
                "production_million_kg": production,
                "source_table": table,
                "unit_note": "DST publishes average yield in hkg/ha; kg/ha = hkg/ha * 100",
            }
        )
    out_df = pd.DataFrame(records).sort_values(["crop", "region_code", "year"])
    out_df.to_csv(out, index=False)
    coverage = (
        out_df.groupby(["crop", "region", "source_table"])["year"]
        .agg(["min", "max", "count"])
        .reset_index()
        .rename(columns={"min": "first_year", "max": "last_year", "count": "n_years"})
    )
    coverage.to_csv(DK / "crop_region_coverage.csv", index=False)
    log(f"Denmark yields {len(out_df)} region-crop-year rows")
    return out_df


# ---------------------------------------------------------------------------
# DMI climate data
# ---------------------------------------------------------------------------

def _paginate_dmi(url: str, params: dict) -> list[dict]:
    features = []
    offset = 0
    while True:
        q = dict(params)
        q["offset"] = offset
        payload = get_json(url, params=q, timeout=180)
        batch = payload.get("features") or []
        features.extend(batch)
        links = {lnk.get("rel"): lnk.get("href") for lnk in payload.get("links") or []}
        if not batch or "next" not in links:
            break
        offset += len(batch)
        if offset > 2_000_000:
            break
    return features


def fetch_dmi_stations(force: bool = False) -> pd.DataFrame:
    cache = RAW / "dmi_climate_stations.csv"
    if cache.exists() and not force:
        return pd.read_csv(cache, dtype={"station_id": str})
    feats = _paginate_dmi(DMI_STATIONS, {"limit": 1000})
    rows = []
    for feat in feats:
        props = feat.get("properties") or {}
        if props.get("country") != "DNK":
            continue
        coords = (feat.get("geometry") or {}).get("coordinates") or [None, None]
        params = props.get("parameterId") or []
        rows.append(
            {
                "station_id": str(props.get("stationId")),
                "name": props.get("name"),
                "longitude": coords[0],
                "latitude": coords[1],
                "operation_from": props.get("operationFrom"),
                "operation_to": props.get("operationTo"),
                "has_mean_temp": "mean_temp" in params,
                "has_acc_precip": "acc_precip" in params,
            }
        )
    df = pd.DataFrame(rows).drop_duplicates("station_id")
    df.to_csv(cache, index=False)
    log(f"DMI Denmark climate stations: {len(df)}")
    return df


def _dmi_daily_year(parameter: str, year: int, force: bool) -> pd.DataFrame:
    cache = RAW / f"dmi_{parameter}_{year}.csv"
    if cache.exists() and not force:
        return pd.read_csv(cache, dtype={"station_id": str})
    log(f"DMI {parameter} {year}")
    feats = _paginate_dmi(
        DMI_VALUES,
        {
            "parameterId": parameter,
            "timeResolution": "day",
            "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z",
            "limit": 300000,
        },
    )
    rows = []
    value_name = "tmean_c" if parameter == "mean_temp" else "precip_mm"
    for feat in feats:
        props = feat.get("properties") or {}
        coords = (feat.get("geometry") or {}).get("coordinates") or [None, None]
        # DMI daily windows are local-time; the from timestamp is the local day.
        stamp = str(props.get("from") or "")
        date = stamp[:10]
        val = props.get("value")
        if not date or val is None:
            continue
        rows.append(
            {
                "station_id": str(props.get("stationId")),
                "date": date,
                value_name: float(val),
                "qc_status": props.get("qcStatus"),
                "longitude": coords[0],
                "latitude": coords[1],
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(["station_id", "date"], keep="last")
    df.to_csv(cache, index=False)
    return df


def _assign_dk_area(lat: float, lon: float) -> str:
    best = None
    best_d = 1e18
    for code, spec in DK_AREAS.items():
        d = (lat - spec["lat"]) ** 2 + (lon - spec["lon"]) ** 2
        if d < best_d:
            best_d = d
            best = code
    return best


def fetch_denmark_climate(force: bool = False) -> pd.DataFrame:
    out = DK / "climate_region_daily.csv"
    coverage_path = DK / "climate_coverage.json"
    if out.exists() and coverage_path.exists() and not force:
        log(f"cached {out.name}")
        return pd.read_csv(out, dtype={"region_code": str})

    stations = fetch_dmi_stations(force=force)
    stations = stations.dropna(subset=["latitude", "longitude"]).copy()
    stations["region_code"] = [
        _assign_dk_area(r.latitude, r.longitude) for r in stations.itertuples(index=False)
    ]
    stations.to_csv(DK / "dmi_stations_assigned.csv", index=False)

    t_frames = []
    p_frames = []
    for year in range(2005, 2026):
        t_frames.append(_dmi_daily_year("mean_temp", year, force))
        p_frames.append(_dmi_daily_year("acc_precip", year, force))
    temp = pd.concat(t_frames, ignore_index=True) if t_frames else pd.DataFrame()
    precip = pd.concat(p_frames, ignore_index=True) if p_frames else pd.DataFrame()

    # Keep Denmark stations only.
    dk_ids = set(stations["station_id"].astype(str))
    if not temp.empty:
        temp["station_id"] = temp["station_id"].astype(str)
        temp = temp[temp["station_id"].isin(dk_ids)]
    if not precip.empty:
        precip["station_id"] = precip["station_id"].astype(str)
        precip = precip[precip["station_id"].isin(dk_ids)]

    station_region = stations.set_index("station_id")["region_code"].to_dict()
    days = pd.date_range("2005-01-01", "2025-12-31", freq="D").strftime("%Y-%m-%d")
    rows = []
    coverage = {"regions": {}, "era5_days_filled": 0, "dmi_source": DMI_VALUES}

    for code, spec in DK_AREAS.items():
        t_ids = stations.loc[
            (stations["region_code"] == code) & (stations["has_mean_temp"]), "station_id"
        ].astype(str).tolist()
        p_ids = stations.loc[
            (stations["region_code"] == code) & (stations["has_acc_precip"]), "station_id"
        ].astype(str).tolist()
        t_sub = temp[temp["station_id"].isin(t_ids)] if not temp.empty else pd.DataFrame()
        p_sub = precip[precip["station_id"].isin(p_ids)] if not precip.empty else pd.DataFrame()
        t_agg = t_sub.groupby("date")["tmean_c"].mean() if not t_sub.empty else pd.Series(dtype=float)
        p_agg = p_sub.groupby("date")["precip_mm"].mean() if not p_sub.empty else pd.Series(dtype=float)
        t_n = t_sub.groupby("date")["tmean_c"].count() if not t_sub.empty else pd.Series(dtype=int)
        p_n = p_sub.groupby("date")["precip_mm"].count() if not p_sub.empty else pd.Series(dtype=int)

        missing_t = sum(1 for d in days if d not in t_agg.index)
        missing_p = sum(1 for d in days if d not in p_agg.index)
        era5 = None
        if missing_t > 30 or missing_p > 30:
            log(f"ERA5-Land weather fallback for {spec['name']}: missing T={missing_t} P={missing_p}")
            cache = RAW / f"era5_daily_dk_{code}.csv"
            if cache.exists() and not force:
                era5 = pd.read_csv(cache)
            else:
                url = (
                    f"{ERA5_URL}?latitude={spec['lat']}&longitude={spec['lon']}"
                    "&start_date=2005-01-01&end_date=2025-12-31"
                    "&daily=temperature_2m_mean,precipitation_sum"
                    "&timezone=Europe%2FCopenhagen"
                )
                payload = get_json(url, timeout=180)
                era5 = pd.DataFrame(
                    {
                        "date": payload["daily"]["time"],
                        "tmean_c": payload["daily"]["temperature_2m_mean"],
                        "precip_mm": payload["daily"]["precipitation_sum"],
                    }
                )
                era5.to_csv(cache, index=False)
                time.sleep(0.35)
            era5["date"] = era5["date"].astype(str)
            era5_idx = era5.set_index("date")
        else:
            era5_idx = None

        filled = 0
        for d in days:
            t_val = float(t_agg[d]) if d in t_agg.index else None
            p_val = float(p_agg[d]) if d in p_agg.index else None
            t_src = "dmi_stations" if t_val is not None else "missing"
            p_src = "dmi_stations" if p_val is not None else "missing"
            if era5_idx is not None and d in era5_idx.index:
                if t_val is None and pd.notna(era5_idx.loc[d, "tmean_c"]):
                    t_val = float(era5_idx.loc[d, "tmean_c"])
                    t_src = "era5_land"
                    filled += 1
                if p_val is None and pd.notna(era5_idx.loc[d, "precip_mm"]):
                    p_val = float(era5_idx.loc[d, "precip_mm"])
                    p_src = "era5_land"
            rows.append(
                {
                    "region_code": code,
                    "region": spec["name"],
                    "date": d,
                    "tmean_c": t_val,
                    "precip_mm": p_val,
                    "n_temp_stations": int(t_n[d]) if d in t_n.index else 0,
                    "n_precip_stations": int(p_n[d]) if d in p_n.index else 0,
                    "temp_source": t_src,
                    "precip_source": p_src,
                }
            )
        coverage["regions"][code] = {
            "region": spec["name"],
            "temp_stations": t_ids,
            "precip_stations": p_ids,
            "missing_temp_days_before_fill": missing_t,
            "missing_precip_days_before_fill": missing_p,
            "era5_days_filled": filled,
        }
        coverage["era5_days_filled"] += filled

    daily = pd.DataFrame(rows)
    daily.to_csv(out, index=False)
    coverage_path.write_text(json.dumps(coverage, indent=2))
    log(f"wrote Denmark climate {daily.shape}")
    return daily


def write_extension_provenance(extra_yields: pd.DataFrame, dk_yields: pd.DataFrame) -> None:
    payload = {
        "sweden_extra_crops": {
            "source": SCB_URL,
            "crops": EXTRA_CROPS,
            "potato_definition": "SCB crop 150 table potatoes (matpotatis); starch potatoes 160 kept separate and not modelled",
            "n_rows": int(len(extra_yields)),
        },
        "soil_moisture": {
            "source": ERA5_URL,
            "product": "ERA5-Land daily volumetric soil water, 0-7 cm and 7-28 cm",
            "unit": "m3/m3",
        },
        "soil_context": {
            "source": SOILGRIDS_URL,
            "citation": "Poggio et al. 2021, SoilGrids 2.0, SOIL, https://doi.org/10.5194/soil-7-217-2021",
            "lucas_note": "LUCAS topsoil microdata require ESDAC registration and were not downloaded.",
            "depths": "0-5 cm and 5-15 cm means converted with SoilGrids d_factor; clay/sand/silt in %, SOC in g/kg",
        },
        "denmark_yields": {
            "hst77": "https://api.statbank.dk/v1/tableinfo/HST77",
            "hst88": "https://api.statbank.dk/v1/tableinfo/HST88",
            "grov88": "https://api.statbank.dk/v1/tableinfo/GROV88",
            "years_regional": "HST77 2006-2024; HST88/GROV88 2025 where published",
            "hst88_2026_note": "HST88 lists 2026, but regional 2026 yields were '..' at fetch time; 2026 is excluded.",
            "unit": "Published hkg/ha converted to kg/ha by multiplying by 100",
            "n_rows": int(len(dk_yields)),
            "oats_definition": "HST77 oats are 'Oats, mixed grains and other grains'; HST88 2025 oats are 'Oats'",
            "rape_definition": "HST77 winter rape ends in 2014; later DST tables publish rape total only",
        },
        "denmark_weather": {
            "source": "https://opendataapi.dmi.dk/v2/climateData/collections/stationValue/items",
            "parameters": {"mean_temp": "daily mean temperature °C", "acc_precip": "daily accumulated precipitation mm"},
            "quality": "DMI climateData stationValue, quality-controlled daily values",
            "era5_fallback": ERA5_URL,
        },
    }
    (REAL / "provenance_extensions.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def run_extensions(force: bool = False) -> None:
    extra_raw = fetch_scb_extra_yields(force=force)
    extra_yields = harmonize_extra_yields(extra_raw)
    fetch_sweden_soil_moisture(force=force)
    fetch_soil_context(force=force)
    dk_yields = fetch_denmark_yields(force=force)
    fetch_denmark_climate(force=force)
    fetch_denmark_soil_moisture(force=force)
    write_extension_provenance(extra_yields, dk_yields)
    log("extensions done")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_extensions(force=args.force)
