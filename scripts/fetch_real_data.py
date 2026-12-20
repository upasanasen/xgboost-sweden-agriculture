"""
Fetch and cache official Swedish yield and climate data.

Sources
-------
1. Statistics Sweden (SCB) PxWeb table SkordarL2
   https://api.scb.se/OV0104/v1/doris/en/ssd/START/JO/JO0601/SkordarL2
   County hectare yields (kg/ha), standard errors, and total production.
   Jordbruksverket JO0601J01 is the same official JO0601 series and is used
   only as a documented fallback if the SCB endpoint fails.

2. SMHI Open Data Meteorological Observations
   https://opendata-download-metobs.smhi.se/api/version/1.0.json
   Parameter 22 monthly mean temperature (°C)
   Parameter 23 monthly precipitation (mm)
   Parameter 2  daily mean temperature (°C)
   Parameter 5  daily precipitation (mm)

3. ERA5 / ERA5-Land via the Open-Meteo archive API, used only as a
   documented spatial fallback when SMHI station history is thin:
   https://archive-api.open-meteo.com/v1/archive

4. SMHI Climate Change Scenario Tool county graphs (EURO-CORDEX, 12.5 km)
   https://www.smhi.se/pd/klimatsystem/climate_scenario/
   RCP4.5 and RCP8.5 ensemble mean and 10th–90th percentile, 1951–2100.
   Public tool: https://www.smhi.se/en/climate/tools-and-inspiration/climate-change-scenario/climate-change-scenario-tool

Usage
-----
    python scripts/fetch_real_data.py
    python scripts/fetch_real_data.py --force
    python scripts/fetch_extensions.py
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "real"
RAW = REAL / "raw"
RAW.mkdir(parents=True, exist_ok=True)

SCB_URL = "https://api.scb.se/OV0104/v1/doris/en/ssd/START/JO/JO0601/SkordarL2"
SJV_URL = (
    "https://statistik.sjv.se/PXWeb/api/v1/sv/"
    "Jordbruksverkets%20statistikdatabas/Skordar/JO0601J01.px"
)
SMHI_BASE = "https://opendata-download-metobs.smhi.se/api/version/1.0"
SMHI_SCENARIO = "https://www.smhi.se/pd/klimatsystem/climate_scenario"
ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"

YEARS = list(range(1965, 2026))
CLIMATE_START = "1964-01-01"
CLIMATE_END = "2025-12-31"

CROPS = {
    "10": "winter_wheat",
    "45": "spring_barley",
    "50": "oats",
}
CROP_SV = {
    "winter_wheat": "höstvete",
    "spring_barley": "vårkorn",
    "oats": "havre",
}

# Modern 21 counties plus predecessor län used before 1997/1998.
MODERN_COUNTIES = {
    "01": "Stockholm",
    "03": "Uppsala",
    "04": "Södermanland",
    "05": "Östergötland",
    "06": "Jönköping",
    "07": "Kronoberg",
    "08": "Kalmar",
    "09": "Gotland",
    "10": "Blekinge",
    "12": "Skåne",
    "13": "Halland",
    "14": "Västra Götaland",
    "17": "Värmland",
    "18": "Örebro",
    "19": "Västmanland",
    "20": "Dalarna",
    "21": "Gävleborg",
    "22": "Västernorrland",
    "23": "Jämtland",
    "24": "Västerbotten",
    "25": "Norrbotten",
}
PREDECESSORS = {
    "11": "Kristianstad",
    "122": "Malmöhus",
    "141": "Göteborg och Bohus",
    "15": "Älvsborg",
    "16": "Skaraborg",
}
# Production-weighted aggregation onto modern counties.
MERGE_GROUPS = {
    "12": ["11", "122"],          # Skåne from 1997
    "14": ["141", "15", "16"],    # Västra Götaland from 1998
}
ALL_REGIONS = ["00"] + list(MODERN_COUNTIES) + list(PREDECESSORS)

SMHI_COUNTY_BACKEND = {
    "01": "stockholms_lan",
    "03": "uppsala_lan",
    "04": "sodermanlands_lan",
    "05": "ostergotlands_lan",
    "06": "jonkopings_lan",
    "07": "kronobergs_lan",
    "08": "kalmar_lan",
    "09": "gotlands_lan",
    "10": "blekinge_lan",
    "12": "skane_lan",
    "13": "hallands_lan",
    "14": "vastra_gotalands_lan",
    "17": "varmlands_lan",
    "18": "orebro_lan",
    "19": "vastmanlands_lan",
    "20": "dalarnas_lan",
    "21": "gavleborgs_lan",
    "22": "vasternorrlands_lan",
    "23": "jamtlands_lan",
    "24": "vasterbottens_lan",
    "25": "norrbottens_lan",
}

COUNTY_CENTROIDS = {
    "01": (59.43, 18.38),
    "03": (60.08, 17.64),
    "04": (59.05, 16.75),
    "05": (58.36, 15.80),
    "06": (57.51, 14.41),
    "07": (56.79, 14.57),
    "08": (57.20, 16.19),
    "09": (57.51, 18.56),
    "10": (56.26, 15.22),
    "12": (55.95, 13.58),
    "13": (56.98, 12.77),
    "14": (58.27, 12.70),
    "17": (59.83, 13.13),
    "18": (59.36, 14.97),
    "19": (59.75, 16.16),
    "20": (60.96, 14.35),
    "21": (61.45, 16.35),
    "22": (63.08, 17.31),
    "23": (63.26, 14.31),
    "24": (64.85, 17.89),
    "25": (66.92, 20.16),
}

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "xgboost-sweden-agriculture/2.0 (research; official open data)"})


def log(msg: str) -> None:
    print(f"[fetch] {msg}", flush=True)


def get_json(url: str, retries: int = 5, timeout: int = 90) -> Any:
    last = None
    for i in range(retries):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 404:
                raise FileNotFoundError(url)
            r.raise_for_status()
            return r.json()
        except FileNotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (2 ** i))
    raise RuntimeError(f"GET failed {url}: {last}")


def get_bytes(url: str, retries: int = 5, timeout: int = 120) -> bytes:
    last = None
    for i in range(retries):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 404:
                return b""
            r.raise_for_status()
            return r.content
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


def parse_number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    text = str(value).strip().replace(",", ".")
    if text in {"", "..", ".", "...", "-", "nan", "None", "NaN"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def is_missing(value: Any) -> bool:
    return parse_number(value) is None


# ---------------------------------------------------------------------------
# Yields
# ---------------------------------------------------------------------------

def fetch_scb_yields(force: bool = False) -> pd.DataFrame:
    out = REAL / "yields_raw_scb.csv"
    if out.exists() and not force:
        log(f"cached {out.name}")
        return pd.read_csv(out, dtype={"region_code": str, "crop_code": str})

    rows: list[dict] = []
    source = "SCB SkordarL2"
    try:
        for start in range(1965, 2026, 10):
            years = [str(y) for y in range(start, min(start + 10, 2026))]
            body = {
                "query": [
                    {"code": "Region", "selection": {"filter": "item", "values": ALL_REGIONS}},
                    {"code": "Groda", "selection": {"filter": "item", "values": list(CROPS)}},
                    {
                        "code": "ContentsCode",
                        "selection": {
                            "filter": "item",
                            "values": ["000004K0", "000005GF", "000005G3", "000005GG"],
                        },
                    },
                    {"code": "Tid", "selection": {"filter": "item", "values": years}},
                ],
                "response": {"format": "json"},
            }
            log(f"SCB POST years {years[0]}-{years[-1]}")
            payload = post_json(SCB_URL, body)
            for entry in payload["data"]:
                region, crop, year = entry["key"]
                vals = entry["values"]
                rows.append(
                    {
                        "region_code": region,
                        "crop_code": crop,
                        "crop": CROPS[crop],
                        "year": int(year),
                        "yield_kg_ha": parse_number(vals[0]),
                        "yield_se": parse_number(vals[1]),
                        "production_tonnes": parse_number(vals[2]),
                        "production_se": parse_number(vals[3]),
                        "source": source,
                    }
                )
    except Exception as exc:  # noqa: BLE001
        log(f"SCB failed ({exc}); trying Jordbruksverket JO0601J01")
        rows = fetch_sjv_yields()
        source = "Jordbruksverket JO0601J01"

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    log(f"wrote {len(df)} raw yield rows from {source}")
    return df


def fetch_sjv_yields() -> list[dict]:
    meta = get_json(SJV_URL)
    # Jordbruksverket uses Swedish dimension codes.
    var = {v["code"]: v for v in meta["variables"]}
    lan_code = "Län" if "Län" in var else list(var)[0]
    groda_code = "Gröda" if "Gröda" in var else "Groda"
    # Map crop names
    crop_map = {}
    for code, text in zip(var[groda_code]["values"], var[groda_code]["valueTexts"]):
        t = text.lower()
        if "höstvete" in t:
            crop_map[code] = "10"
        elif "vårkorn" in t:
            crop_map[code] = "45"
        elif t.strip() in {"havre", "50 havre"} or t.endswith("havre"):
            crop_map[code] = "50"
    years = [v for v in var["År"]["values"] if v.isdigit() and 1965 <= int(v) <= 2025]
    # Contents: hektarskörd and medelfel if present
    contents = var.get("Tabellinnehåll") or var.get("ContentsCode")
    body = {
        "query": [
            {"code": lan_code, "selection": {"filter": "item", "values": var[lan_code]["values"]}},
            {"code": groda_code, "selection": {"filter": "item", "values": list(crop_map)}},
            {"code": "År", "selection": {"filter": "item", "values": years}},
        ],
        "response": {"format": "json"},
    }
    payload = post_json(SJV_URL, body)
    rows = []
    # Fallback parser: keep yield if identifiable; SE may be absent.
    for entry in payload["data"]:
        keys = entry["key"]
        region = str(keys[0]).zfill(2) if str(keys[0]).isdigit() else str(keys[0])
        crop_code = crop_map.get(keys[1])
        year = int(keys[-1])
        yield_kg = parse_number(entry["values"][0])
        rows.append(
            {
                "region_code": region,
                "crop_code": crop_code,
                "crop": CROPS.get(crop_code, crop_code),
                "year": year,
                "yield_kg_ha": yield_kg,
                "yield_se": None,
                "production_tonnes": parse_number(entry["values"][2]) if len(entry["values"]) > 2 else None,
                "production_se": None,
                "source": "Jordbruksverket JO0601J01",
            }
        )
    return rows


def harmonize_yields(raw: pd.DataFrame) -> pd.DataFrame:
    """Map predecessor counties onto the 21 modern län.

    Aggregation method (documented):
    When a modern county series is missing and predecessor län exist, hectare
    yield is the production-weighted mean of predecessor yields:

        yield = 1000 * sum(production_tonnes) / sum(area_ha)
        area_ha = 1000 * production_tonnes / yield_kg_ha

    If production is missing but yields exist, an unweighted mean of available
    predecessor yields is used and flagged. Official '..' gaps stay missing.
    Northern counties without a crop remain absent; yields are never imputed.
    """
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

                if (yield_kg is None) and code in MERGE_GROUPS:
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
                        if all(area is not None and area > 0 for _, area, _, _ in parts) and len(parts) == len(MERGE_GROUPS[code]):
                            total_prod = sum(p_prod for _, _, _, p_prod in parts)
                            total_area = sum(area for _, area, _, _ in parts)
                            yield_kg = 1000.0 * total_prod / total_area
                            production = total_prod
                            method = "production_weighted_predecessor_merge"
                        elif all(area is not None and area > 0 for _, area, _, _ in parts):
                            total_prod = sum(p_prod for _, _, _, p_prod in parts)
                            total_area = sum(area for _, area, _, _ in parts)
                            yield_kg = 1000.0 * total_prod / total_area
                            production = total_prod
                            method = "production_weighted_partial_predecessor_merge"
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
                    # SCB SkordarL2 modern vintages publish yield SE as percent
                    # (observed values typically 0.5–8). Values above 30 are treated
                    # as kg/ha. Relative SE >= 15% is flagged uncertain and later
                    # excluded from model fitting.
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
                        "crop_sv": CROP_SV[crop],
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
    out.to_csv(REAL / "yields_county_year.csv", index=False)
    pd.DataFrame(notes).to_csv(REAL / "yield_aggregation_log.csv", index=False)
    log(f"harmonized yields: {len(out)} county-crop-year rows")
    return out


# ---------------------------------------------------------------------------
# SMHI observations
# ---------------------------------------------------------------------------

def parse_smhi_csv(content: bytes, value_name: str) -> pd.DataFrame:
    if not content:
        return pd.DataFrame(columns=["date", value_name, "quality"])
    text = content.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        if "Representativ" in line or line.lower().startswith("från datum"):
            header_idx = i
            break
    if header_idx is None:
        return pd.DataFrame(columns=["date", value_name, "quality"])
    reader = csv.reader(io.StringIO("\n".join(lines[header_idx:])), delimiter=";")
    header = next(reader)
    # Find value and quality columns
    value_idx = None
    quality_idx = None
    date_idx = None
    for i, col in enumerate(header):
        cl = col.lower()
        if "representativ" in cl:
            date_idx = i
        elif "kvalitet" in cl:
            quality_idx = i
        elif value_idx is None and i >= 3 and "tidsutsnitt" not in cl and col.strip():
            value_idx = i
    if date_idx is None:
        date_idx = 2
    if value_idx is None:
        value_idx = 3
    rows = []
    for rec in reader:
        if len(rec) <= max(date_idx, value_idx):
            continue
        date = rec[date_idx].strip()
        val = parse_number(rec[value_idx])
        quality = rec[quality_idx].strip() if quality_idx is not None and len(rec) > quality_idx else ""
        if not date or val is None:
            continue
        rows.append({"date": date, value_name: val, "quality": quality})
    return pd.DataFrame(rows)


def station_periods(parameter: int, station: str) -> list[str]:
    meta = get_json(f"{SMHI_BASE}/parameter/{parameter}/station/{station}.json")
    return [p["key"] for p in meta.get("period", [])]


def download_station(parameter: int, station: str, value_name: str, force: bool = False) -> pd.DataFrame:
    cache = RAW / f"smhi_p{parameter}_{station}.csv"
    if cache.exists() and not force:
        return pd.read_csv(cache)
    frames = []
    try:
        periods = station_periods(parameter, station)
    except Exception as exc:  # noqa: BLE001
        log(f"station meta fail p{parameter} {station}: {exc}")
        periods = ["corrected-archive", "latest-months"]
    for period in periods:
        if period == "latest-day":
            continue
        url = f"{SMHI_BASE}/parameter/{parameter}/station/{station}/period/{period}/data.csv"
        try:
            content = get_bytes(url)
        except Exception as exc:  # noqa: BLE001
            log(f"download fail {url}: {exc}")
            continue
        df = parse_smhi_csv(content, value_name)
        if not df.empty:
            df["period"] = period
            frames.append(df)
    if not frames:
        empty = pd.DataFrame(columns=["date", value_name, "quality", "period"])
        empty.to_csv(cache, index=False)
        return empty
    df = pd.concat(frames, ignore_index=True)
    # Prefer corrected-archive over latest-months on duplicate dates.
    df["period_rank"] = df["period"].map({"corrected-archive": 0, "latest-months": 1}).fillna(2)
    df = df.sort_values(["date", "period_rank"]).drop_duplicates("date", keep="first")
    df = df.drop(columns=["period_rank"])
    df.to_csv(cache, index=False)
    return df


def load_stations(parameter: int) -> pd.DataFrame:
    meta = get_json(f"{SMHI_BASE}/parameter/{parameter}.json")
    rows = []
    for s in meta.get("station", []):
        rows.append(
            {
                "station_id": str(s["key"]),
                "name": s.get("name"),
                "latitude": s.get("latitude"),
                "longitude": s.get("longitude"),
                "from_ms": s.get("from"),
                "to_ms": s.get("to"),
                "active": s.get("active"),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(RAW / f"smhi_stations_p{parameter}.csv", index=False)
    return df


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def point_in_polygon(lon: float, lat: float, polygon: list) -> bool:
    # polygon: list of rings; use outer ring
    ring = polygon[0]
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        intersects = ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-15) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def load_county_polygons(force: bool = False) -> dict:
    path = RAW / "smhi_counties.geojson"
    if path.exists() and not force:
        geo = json.loads(path.read_text())
    else:
        geo = get_json(f"{SMHI_SCENARIO}/maps/counties.json")
        path.write_text(json.dumps(geo))
    backend_to_code = {v: k for k, v in SMHI_COUNTY_BACKEND.items()}
    out = {}
    for feat in geo["features"]:
        backend = feat["properties"]["backend"]
        code = backend_to_code.get(backend)
        if not code:
            continue
        geom = feat["geometry"]
        if geom["type"] == "Polygon":
            polys = [geom["coordinates"]]
        else:
            polys = geom["coordinates"]
        out[code] = polys
    return out


def assign_station_county(lat: float, lon: float, polygons: dict) -> str | None:
    for code, polys in polygons.items():
        for poly in polys:
            if point_in_polygon(lon, lat, poly):
                return code
    return None


def select_stations(stations: pd.DataFrame, polygons: dict, max_per_county: int, min_year: int = 1964) -> pd.DataFrame:
    # Keep stations overlapping the climate window.
    start_ms = int(pd.Timestamp(f"{min_year}-01-01").timestamp() * 1000)
    end_ms = int(pd.Timestamp("2024-01-01").timestamp() * 1000)
    df = stations.dropna(subset=["latitude", "longitude"]).copy()
    df["county_code"] = [
        assign_station_county(r.latitude, r.longitude, polygons) for r in df.itertuples()
    ]
    selected = []
    for code, (clat, clon) in COUNTY_CENTROIDS.items():
        inside = df[df["county_code"] == code].copy()
        inside["dist_km"] = [
            haversine_km(clat, clon, r.latitude, r.longitude) for r in inside.itertuples()
        ]
        inside["overlap"] = [
            (r.from_ms is not None and r.to_ms is not None and r.from_ms <= start_ms and r.to_ms >= end_ms)
            for r in inside.itertuples()
        ]
        # Prefer stations whose metadata covers more of 1964-2025, then nearer stations.
        # Ranking only by distance previously selected short historical stations and
        # left long modern gaps.
        window_start = start_ms
        window_end = int(pd.Timestamp("2025-12-31").timestamp() * 1000)
        cover_ms = []
        for r in inside.itertuples():
            if r.from_ms is None or r.to_ms is None:
                cover_ms.append(0)
            else:
                cover_ms.append(max(0, min(r.to_ms, window_end) - max(r.from_ms, window_start)))
        inside["cover_ms"] = cover_ms
        ranked = inside.sort_values(["cover_ms", "dist_km"], ascending=[False, True])
        pick = ranked.head(max_per_county)
        if pick.empty or pick["cover_ms"].max() <= 0:
            # Nearby-station spatial fallback within 80 km.
            near = df.copy()
            near["dist_km"] = [
                haversine_km(clat, clon, r.latitude, r.longitude) for r in near.itertuples()
            ]
            near = near[near["dist_km"] <= 80].copy()
            cover_ms = []
            for r in near.itertuples():
                if r.from_ms is None or r.to_ms is None:
                    cover_ms.append(0)
                else:
                    cover_ms.append(max(0, min(r.to_ms, window_end) - max(r.from_ms, window_start)))
            near["cover_ms"] = cover_ms
            near = near.sort_values(["cover_ms", "dist_km"], ascending=[False, True])
            pick = near.head(max_per_county)
            pick = pick.copy()
            pick["fallback"] = "nearby_station"
        else:
            pick = pick.copy()
            pick["fallback"] = "in_county"
        pick["assigned_county"] = code
        selected.append(pick)
    out = pd.concat(selected, ignore_index=True)
    return out


def download_selected(parameter: int, stations: pd.DataFrame, value_name: str, force: bool) -> dict[str, pd.DataFrame]:
    ids = sorted(stations["station_id"].unique())
    log(f"downloading SMHI parameter {parameter} for {len(ids)} stations")
    result = {}

    def _one(sid: str):
        return sid, download_station(parameter, sid, value_name, force=force)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_one, sid) for sid in ids]
        done = 0
        for fut in as_completed(futs):
            sid, df = fut.result()
            result[sid] = df
            done += 1
            if done % 20 == 0 or done == len(ids):
                log(f"  p{parameter}: {done}/{len(ids)}")
    return result


def fetch_era5_county(code: str, force: bool = False) -> pd.DataFrame:
    cache = RAW / f"era5_daily_{code}.csv"
    if cache.exists() and not force:
        return pd.read_csv(cache)
    lat, lon = COUNTY_CENTROIDS[code]
    url = (
        f"{ERA5_URL}?latitude={lat}&longitude={lon}"
        f"&start_date={CLIMATE_START}&end_date={CLIMATE_END}"
        "&daily=temperature_2m_mean,precipitation_sum"
        "&timezone=Europe%2FStockholm"
    )
    payload = get_json(url, timeout=180)
    daily = payload["daily"]
    df = pd.DataFrame(
        {
            "date": daily["time"],
            "tmean_c": daily["temperature_2m_mean"],
            "precip_mm": daily["precipitation_sum"],
        }
    )
    df.to_csv(cache, index=False)
    time.sleep(0.4)
    return df


def month_from_date(series: pd.Series) -> pd.Series:
    return series.astype(str).str.slice(0, 7)


def build_county_climate(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    monthly_path = REAL / "climate_county_month.csv"
    daily_path = REAL / "climate_county_daily.csv"
    coverage_path = REAL / "climate_coverage.json"
    if monthly_path.exists() and daily_path.exists() and coverage_path.exists() and not force:
        log("cached county climate tables")
        return (
            pd.read_csv(monthly_path, dtype={"county_code": str}),
            pd.read_csv(daily_path, dtype={"county_code": str}),
            json.loads(coverage_path.read_text()),
        )

    polygons = load_county_polygons(force=force)
    st22 = load_stations(22)
    st23 = load_stations(23)
    st2 = load_stations(2)
    st5 = load_stations(5)

    sel22 = select_stations(st22, polygons, max_per_county=6)
    sel23 = select_stations(st23, polygons, max_per_county=8)
    sel2 = select_stations(st2, polygons, max_per_county=3)
    sel5 = select_stations(st5, polygons, max_per_county=4)
    sel22.to_csv(REAL / "stations_monthly_temp.csv", index=False)
    sel23.to_csv(REAL / "stations_monthly_precip.csv", index=False)
    sel2.to_csv(REAL / "stations_daily_temp.csv", index=False)
    sel5.to_csv(REAL / "stations_daily_precip.csv", index=False)

    d22 = download_selected(22, sel22, "tmean_c", force)
    d23 = download_selected(23, sel23, "precip_mm", force)
    d2 = download_selected(2, sel2, "tmean_c", force)
    d5 = download_selected(5, sel5, "precip_mm", force)

    monthly_rows = []
    daily_rows = []
    coverage = {"counties": {}, "era5_fallback_months": 0, "era5_fallback_days": 0}

    months = pd.period_range("1964-01", "2025-12", freq="M").astype(str)
    days = pd.date_range(CLIMATE_START, CLIMATE_END, freq="D").strftime("%Y-%m-%d")

    for code, name in MODERN_COUNTIES.items():
        log(f"aggregating climate for {name}")
        # Monthly temperature
        t_ids = sel22.loc[sel22["assigned_county"] == code, "station_id"].tolist()
        p_ids = sel23.loc[sel23["assigned_county"] == code, "station_id"].tolist()
        t_month = []
        for sid in t_ids:
            df = d22.get(sid, pd.DataFrame())
            if df.empty:
                continue
            tmp = df.copy()
            tmp["month"] = tmp["date"].astype(str).str.slice(0, 7)
            tmp = tmp.groupby("month", as_index=False)["tmean_c"].mean()
            tmp["station_id"] = sid
            t_month.append(tmp)
        p_month = []
        for sid in p_ids:
            df = d23.get(sid, pd.DataFrame())
            if df.empty:
                continue
            tmp = df.copy()
            tmp["month"] = tmp["date"].astype(str).str.slice(0, 7)
            tmp = tmp.groupby("month", as_index=False)["precip_mm"].mean()
            tmp["station_id"] = sid
            p_month.append(tmp)
        t_cat = pd.concat(t_month, ignore_index=True) if t_month else pd.DataFrame(columns=["month", "tmean_c"])
        p_cat = pd.concat(p_month, ignore_index=True) if p_month else pd.DataFrame(columns=["month", "precip_mm"])
        t_agg = t_cat.groupby("month")["tmean_c"].mean() if not t_cat.empty else pd.Series(dtype=float)
        p_agg = p_cat.groupby("month")["precip_mm"].mean() if not p_cat.empty else pd.Series(dtype=float)
        t_n = t_cat.groupby("month")["tmean_c"].count() if not t_cat.empty else pd.Series(dtype=int)
        p_n = p_cat.groupby("month")["precip_mm"].count() if not p_cat.empty else pd.Series(dtype=int)

        # Daily
        td_ids = sel2.loc[sel2["assigned_county"] == code, "station_id"].tolist()
        pd_ids = sel5.loc[sel5["assigned_county"] == code, "station_id"].tolist()
        t_daily_frames = []
        for sid in td_ids:
            df = d2.get(sid, pd.DataFrame())
            if df.empty:
                continue
            tmp = df[["date", "tmean_c"]].copy()
            tmp["date"] = tmp["date"].astype(str).str.slice(0, 10)
            tmp["station_id"] = sid
            t_daily_frames.append(tmp)
        p_daily_frames = []
        for sid in pd_ids:
            df = d5.get(sid, pd.DataFrame())
            if df.empty:
                continue
            tmp = df[["date", "precip_mm"]].copy()
            tmp["date"] = tmp["date"].astype(str).str.slice(0, 10)
            tmp["station_id"] = sid
            p_daily_frames.append(tmp)
        t_dcat = pd.concat(t_daily_frames, ignore_index=True) if t_daily_frames else pd.DataFrame(columns=["date", "tmean_c"])
        p_dcat = pd.concat(p_daily_frames, ignore_index=True) if p_daily_frames else pd.DataFrame(columns=["date", "precip_mm"])
        t_dagg = t_dcat.groupby("date")["tmean_c"].mean() if not t_dcat.empty else pd.Series(dtype=float)
        p_dagg = p_dcat.groupby("date")["precip_mm"].mean() if not p_dcat.empty else pd.Series(dtype=float)

        missing_months = [m for m in months if m not in t_agg.index or m not in p_agg.index]
        missing_days_t = sum(1 for d in days if d not in t_dagg.index)
        missing_days_p = sum(1 for d in days if d not in p_dagg.index)
        need_era5 = bool(missing_months) or missing_days_t > 30 or missing_days_p > 30
        era5 = None
        if need_era5:
            log(f"  ERA5-Land fallback for {name}: missing months={len(missing_months)}, "
                f"missing daily T={missing_days_t}, P={missing_days_p}")
            era5 = fetch_era5_county(code, force=force)
            era5["date"] = era5["date"].astype(str)
            era5["month"] = era5["date"].str.slice(0, 7)

        era5_months = 0
        for m in months:
            t_src = "smhi_stations"
            p_src = "smhi_stations"
            t_val = float(t_agg[m]) if m in t_agg.index else None
            p_val = float(p_agg[m]) if m in p_agg.index else None
            n_t = int(t_n[m]) if m in t_n.index else 0
            n_p = int(p_n[m]) if m in p_n.index else 0
            if (t_val is None or p_val is None) and era5 is not None:
                sub = era5[era5["month"] == m]
                if t_val is None and not sub.empty:
                    t_val = float(sub["tmean_c"].mean())
                    t_src = "era5_land"
                    era5_months += 1
                if p_val is None and not sub.empty:
                    p_val = float(sub["precip_mm"].sum())
                    p_src = "era5_land"
            monthly_rows.append(
                {
                    "county_code": code,
                    "county": name,
                    "month": m,
                    "year": int(m[:4]),
                    "mon": int(m[5:7]),
                    "tmean_c": t_val,
                    "precip_mm": p_val,
                    "n_temp_stations": n_t,
                    "n_precip_stations": n_p,
                    "temp_source": t_src if t_val is not None else "missing",
                    "precip_source": p_src if p_val is not None else "missing",
                }
            )

        era5_days = 0
        era5_idx = era5.set_index("date") if era5 is not None else None
        for d in days:
            t_val = float(t_dagg[d]) if d in t_dagg.index else None
            p_val = float(p_dagg[d]) if d in p_dagg.index else None
            t_src = "smhi_stations" if t_val is not None else "missing"
            p_src = "smhi_stations" if p_val is not None else "missing"
            if era5_idx is not None and d in era5_idx.index:
                if t_val is None and pd.notna(era5_idx.loc[d, "tmean_c"]):
                    t_val = float(era5_idx.loc[d, "tmean_c"])
                    t_src = "era5_land"
                    era5_days += 1
                if p_val is None and pd.notna(era5_idx.loc[d, "precip_mm"]):
                    p_val = float(era5_idx.loc[d, "precip_mm"])
                    p_src = "era5_land"
            daily_rows.append(
                {
                    "county_code": code,
                    "county": name,
                    "date": d,
                    "tmean_c": t_val,
                    "precip_mm": p_val,
                    "temp_source": t_src,
                    "precip_source": p_src,
                }
            )

        coverage["counties"][code] = {
            "county": name,
            "monthly_temp_stations": t_ids,
            "monthly_precip_stations": p_ids,
            "daily_temp_stations": td_ids,
            "daily_precip_stations": pd_ids,
            "era5_months_filled": era5_months,
            "era5_days_filled": era5_days,
            "used_era5": need_era5,
        }
        coverage["era5_fallback_months"] += era5_months
        coverage["era5_fallback_days"] += era5_days

    monthly = pd.DataFrame(monthly_rows)
    daily = pd.DataFrame(daily_rows)
    monthly.to_csv(monthly_path, index=False)
    daily.to_csv(daily_path, index=False)
    coverage_path.write_text(json.dumps(coverage, indent=2))
    log(f"wrote monthly {monthly.shape} daily {daily.shape}")
    return monthly, daily, coverage


# ---------------------------------------------------------------------------
# SMHI scenarios
# ---------------------------------------------------------------------------

def fetch_scenarios(force: bool = False) -> pd.DataFrame:
    out = REAL / "scenarios_county_month.csv"
    if out.exists() and not force:
        log(f"cached {out.name}")
        return pd.read_csv(out, dtype={"county_code": str})

    # SMHI publishes county graphs for annual and meteorological seasons.
    # Individual calendar-month graph files are not available at this endpoint.
    seasons = ["ANN", "DJF", "MAM", "JJA", "SON"]
    rows = []
    for code, backend in SMHI_COUNTY_BACKEND.items():
        for scenario in ("rcp45", "rcp85"):
            for indicator, value_type in (("tas", "anom"), ("tas", ""), ("pr", "anom"), ("pr", "")):
                folder = f"{indicator}{value_type.capitalize() if value_type else ''}"
                # SMHI uses tasAnom / prAnom / tas / pr
                if value_type == "anom":
                    folder = f"{indicator}Anom"
                    file_prefix = f"{indicator}Anom"
                else:
                    folder = indicator
                    file_prefix = indicator
                for season in seasons:
                    url = (
                        f"{SMHI_SCENARIO}/met/{folder}/{scenario}/graphs/"
                        f"{file_prefix}_{scenario}_{season}_yr_1951_2100_{backend}.json"
                    )
                    try:
                        payload = get_json(url)
                    except Exception as exc:  # noqa: BLE001
                        log(f"scenario miss {url}: {exc}")
                        continue
                    for rec in payload.get("data", []):
                        year = int(rec["year"])
                        if year < 1990 or year > 2070:
                            continue
                        p10, p90 = (None, None)
                        if rec.get("ensemble_perc_10_90"):
                            p10, p90 = rec["ensemble_perc_10_90"]
                        rows.append(
                            {
                                "county_code": code,
                                "county": MODERN_COUNTIES[code],
                                "scenario": scenario,
                                "scenario_label": "RCP4.5" if scenario == "rcp45" else "RCP8.5",
                                "indicator": indicator,
                                "value_type": "anomaly" if value_type == "anom" else "absolute",
                                "season": season,
                                "year": year,
                                "ensemble_mean": rec.get("ensemble_mean"),
                                "ensemble_p10": p10,
                                "ensemble_p90": p90,
                                "obs_based": rec.get("obs_based"),
                                "num_models": payload.get("num_models"),
                                "unit": (payload.get("unit") or {}).get("en"),
                                "source_url": url,
                            }
                        )
                    time.sleep(0.05)
        log(f"scenarios fetched for {MODERN_COUNTIES[code]}")
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    meta = {
        "source": "SMHI Climate Change Scenario Tool, county graphs",
        "tool_url": "https://www.smhi.se/en/climate/tools-and-inspiration/climate-change-scenario/climate-change-scenario-tool",
        "data_root": SMHI_SCENARIO,
        "scenarios": ["RCP4.5", "RCP8.5"],
        "reference_period_anomalies": "1971-2000",
        "ensemble": "EURO-CORDEX regional ensemble published by SMHI; num_models recorded per file",
        "note": (
            "SMHI publishes RCP4.5 and RCP8.5 county series. These are the official "
            "Swedish regional counterparts used here for SSP2-4.5 / SSP5-8.5 planning "
            "brackets. SSP-labelled graph files were not available at the same endpoint."
        ),
    }
    (REAL / "scenario_provenance.json").write_text(json.dumps(meta, indent=2))
    log(f"wrote {len(df)} scenario rows")
    return df


def write_provenance(yields: pd.DataFrame, coverage: dict) -> None:
    grown = (
        yields.groupby(["crop", "county"])["year"]
        .agg(["min", "max", "count"])
        .reset_index()
        .rename(columns={"min": "first_year", "max": "last_year", "count": "n_years"})
    )
    grown.to_csv(REAL / "crop_county_coverage.csv", index=False)
    payload = {
        "yield_source": SCB_URL,
        "yield_fallback": SJV_URL,
        "climate_obs": "https://opendata-download-metobs.smhi.se/api/version/1.0.json",
        "era5_fallback": ERA5_URL,
        "scenarios": "https://www.smhi.se/en/climate/tools-and-inspiration/climate-change-scenario/climate-change-scenario-tool",
        "years": [1965, 2025],
        "crops": CROPS,
        "n_yield_rows": int(len(yields)),
        "n_uncertain_yields": int(yields["uncertain"].sum()) if "uncertain" in yields else None,
        "climate_coverage": {
            "era5_fallback_months": coverage.get("era5_fallback_months"),
            "era5_fallback_days": coverage.get("era5_fallback_days"),
        },
        "aggregation": {
            "skane": "Kristianstad (11) + Malmöhus (122) through 1996, production-weighted",
            "vastra_gotaland": "Göteborg och Bohus (141) + Älvsborg (15) + Skaraborg (16) through 1997, production-weighted",
        },
        "units": {"yield": "kg/ha", "temperature": "°C", "precipitation": "mm"},
    }
    (REAL / "provenance.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Ignore caches and re-download")
    parser.add_argument("--skip-climate", action="store_true")
    parser.add_argument("--skip-scenarios", action="store_true")
    args = parser.parse_args()

    REAL.mkdir(parents=True, exist_ok=True)
    raw = fetch_scb_yields(force=args.force)
    yields = harmonize_yields(raw)
    coverage = {}
    if not args.skip_climate:
        _, _, coverage = build_county_climate(force=args.force)
    if not args.skip_scenarios:
        fetch_scenarios(force=args.force)
    write_provenance(yields, coverage)
    from fetch_extensions import run_extensions

    run_extensions(force=args.force)
    log("done")


if __name__ == "__main__":
    main()
