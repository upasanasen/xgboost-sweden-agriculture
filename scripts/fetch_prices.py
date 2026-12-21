"""
Fetch official Swedish and Danish crop prices and official EUR exchange rates.

Sources
-------
1. Jordbruksverket JO1001L1 annual settlement prices (avräkningspriser),
   SEK per 100 kg, 2015–2025.
   https://statistik.jordbruksverket.se/PXWeb/api/v1/sv/Jordbruksverkets%20statistikdatabas/Priser%20och%20prisindex/Priser/Avrakningspriser20/JO1001L1.px

2. Statistics Denmark LPRIS31 annual agricultural output prices, 2015–2023,
   DKK per 100 kg. Used for the 2018 drought valuation.
   https://api.statbank.dk/v1/tableinfo/LPRIS31

3. Statistics Denmark LPRIS32 annual agricultural output prices, 2020–2025,
   DKK per 100 kg. Used for the latest published annual Danish prices.
   https://api.statbank.dk/v1/tableinfo/LPRIS32

4. Sveriges Riksbank SWEA daily SEK per 1 EUR (SEKEURPMI). The annual rate
   used downstream is the arithmetic mean of the official daily observations
   in that calendar year.
   https://api.riksbank.se/swea/v1/Observations/SEKEURPMI/{from}/{to}

5. Statistics Denmark DNVALA, Danmarks Nationalbank yearly average exchange
   rates, DKK per 100 EUR. Converted to DKK per 1 EUR by dividing by 100.
   https://api.statbank.dk/v1/tableinfo/DNVALA

Missing official values stay missing. No price or exchange rate is imputed.
"""
from __future__ import annotations

import argparse
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
PRICE_DIR = ROOT / "data" / "real" / "prices"
RAW = PRICE_DIR / "raw"
PRICE_DIR.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)

JO1001_URL = (
    "https://statistik.jordbruksverket.se/PXWeb/api/v1/sv/"
    "Jordbruksverkets%20statistikdatabas/Priser%20och%20prisindex/"
    "Priser/Avrakningspriser20/JO1001L1.px"
)
STATBANK_DATA = "https://api.statbank.dk/v1/data"
RIKSBANK_OBS = "https://api.riksbank.se/swea/v1/Observations/SEKEURPMI/{start}/{end}"

SESSION = requests.Session()
SESSION.headers.update(
    {"User-Agent": "xgboost-sweden-agriculture/4.0 (research; official open data)"}
)

# Official product codes mapped to the modelled crops. Labels are the
# published series names, not inferred farm-gate contracts.
SWEDEN_PRODUCTS = {
    "1": {
        "crop": "winter_wheat",
        "product": "Höstvete",
        "product_en": "Winter wheat",
        "unit": "SEK per 100 kg",
    },
    "5": {
        "crop": "spring_barley",
        "product": "Korn",
        "product_en": "Barley",
        "unit": "SEK per 100 kg",
        "note": "JO1001 publishes barley (korn), not a separate spring-barley settlement price.",
    },
    "8": {
        "crop": "oats",
        "product": "Foderhavre",
        "product_en": "Feed oats",
        "unit": "SEK per 100 kg",
        "note": "JO1001 publishes feed oats (foderhavre); a separate milling-oats series is not in this table.",
    },
    "10": {
        "crop": "winter_rape",
        "product": "Raps",
        "product_en": "Rape",
        "unit": "SEK per 100 kg",
    },
    "19": {
        "crop": "potatoes",
        "product": "Matpotatis",
        "product_en": "Table potatoes",
        "unit": "SEK per 100 kg",
        "note": "Southern and central Sweden; June–August prices refer to early potatoes.",
    },
    "11": {
        "crop": "sugar_beet",
        "product": "Sockerbetor",
        "product_en": "Sugar beet",
        "unit": "SEK per 100 kg",
        "note": "Price at 16% sugar content.",
    },
}

DENMARK_PRODUCTS = {
    "1000": {
        "crop": "winter_wheat",
        "product": "Soft wheat",
        "unit": "DKK per 100 kg",
    },
    "1010": {
        "crop": "spring_barley",
        "product": "Barley",
        "unit": "DKK per 100 kg",
        "note": "LPRIS publishes barley, not a separate spring-barley settlement price.",
    },
    "1015": {
        "crop": "oats",
        "product": "Oats",
        "unit": "DKK per 100 kg",
        "note": "Danish yield series for 2006–2024 is oats, mixed grains and other grains.",
    },
    "1025": {
        "crop": "rape_total",
        "product": "Rape",
        "unit": "DKK per 100 kg",
    },
    "1170": {
        "crop": "potatoes",
        "product": "Potatoes for consumption",
        "unit": "DKK per 100 kg",
    },
    "1035": {
        "crop": "sugar_beet",
        "product": "Sugar beet, unit value",
        "unit": "DKK per 100 kg",
    },
}

PRICE_YEARS = (2018, 2025)


def log(msg: str) -> None:
    print(f"[prices] {msg}", flush=True)


def parse_number(value) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", ".")
    if text in {"", ".", "..", "...", "-", ":", "NA", "nan"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def fetch_sweden_prices(force: bool) -> pd.DataFrame:
    raw_path = RAW / "jo1001l1.json"
    if raw_path.exists() and not force:
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
    else:
        query = {
            "query": [
                {
                    "code": "Produkter",
                    "selection": {"filter": "item", "values": list(SWEDEN_PRODUCTS)},
                },
                {
                    "code": "År",
                    "selection": {
                        "filter": "item",
                        "values": [str(i) for i in range(11)],
                    },
                },
            ],
            "response": {"format": "json"},
        }
        resp = SESSION.post(JO1001_URL, json=query, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        raw_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    year_codes = {str(i): 2015 + i for i in range(11)}
    rows = []
    for rec in payload["data"]:
        product_code, year_code = rec["key"]
        meta = SWEDEN_PRODUCTS[product_code]
        price = parse_number(rec["values"][0])
        rows.append(
            {
                "country": "Sweden",
                "crop": meta["crop"],
                "year": year_codes[year_code],
                "product_code": product_code,
                "product": meta["product"],
                "product_en": meta["product_en"],
                "price_per_100kg": price,
                "currency": "SEK",
                "unit": meta["unit"],
                "source": "Jordbruksverket JO1001L1",
                "source_url": JO1001_URL,
                "note": meta.get("note", ""),
            }
        )
    out = pd.DataFrame(rows).sort_values(["crop", "year"])
    out.to_csv(PRICE_DIR / "sweden_settlement_prices.csv", index=False)
    log(f"wrote Sweden prices n={len(out)} missing={int(out.price_per_100kg.isna().sum())}")
    return out


def _statbank_csv(table: str, variables: list[dict]) -> pd.DataFrame:
    resp = SESSION.post(
        STATBANK_DATA,
        json={"table": table, "format": "CSV", "lang": "en", "variables": variables},
        timeout=60,
    )
    resp.raise_for_status()
    text = resp.content.decode("utf-8-sig")
    (RAW / f"{table.lower()}.csv").write_text(text, encoding="utf-8")
    return pd.read_csv(io.StringIO(text), sep=";")


def fetch_denmark_prices(force: bool) -> pd.DataFrame:
    frames = []
    for table, years in (("LPRIS31", list(range(2015, 2024))), ("LPRIS32", list(range(2020, 2026)))):
        raw_path = RAW / f"{table.lower()}.csv"
        if raw_path.exists() and not force:
            raw = pd.read_csv(raw_path, sep=";")
        else:
            raw = _statbank_csv(
                table,
                [
                    {"code": "PRODUKT", "values": list(DENMARK_PRODUCTS)},
                    {"code": "ENHED", "values": ["320"]},
                    {"code": "Tid", "values": [str(y) for y in years]},
                ],
            )
        # StatBank CSV uses the English product label, including the unit suffix.
        label_to_code = {}
        for code, meta in DENMARK_PRODUCTS.items():
            label_to_code[f"{meta['product']} ({meta['unit']})"] = code
            label_to_code[meta["product"]] = code
        for rec in raw.itertuples(index=False):
            label = str(rec.PRODUKT).strip()
            code = label_to_code.get(label)
            if code is None:
                # Fallback: match the product stem before the unit parenthesis.
                stem = label.split(" (")[0].strip()
                code = label_to_code.get(stem)
            if code is None:
                raise RuntimeError(f"Unmapped {table} product label: {label}")
            meta = DENMARK_PRODUCTS[code]
            frames.append(
                {
                    "country": "Denmark",
                    "crop": meta["crop"],
                    "year": int(rec.TID),
                    "product_code": code,
                    "product": meta["product"],
                    "product_en": meta["product"],
                    "price_per_100kg": parse_number(rec.INDHOLD),
                    "currency": "DKK",
                    "unit": meta["unit"],
                    "source": f"Statistics Denmark {table}",
                    "source_url": f"https://api.statbank.dk/v1/tableinfo/{table}",
                    "note": meta.get("note", ""),
                    "table": table,
                }
            )
    out = pd.DataFrame(frames).sort_values(["crop", "year", "table"])
    # Prefer the currently published table when both cover a year: LPRIS32 from 2020.
    preferred = []
    for (crop, year), g in out.groupby(["crop", "year"], sort=False):
        if (g["table"] == "LPRIS32").any() and year >= 2020:
            preferred.append(g[g["table"] == "LPRIS32"].iloc[0])
        else:
            preferred.append(g[g["table"] == "LPRIS31"].iloc[0] if (g["table"] == "LPRIS31").any() else g.iloc[0])
    chosen = pd.DataFrame(preferred).drop(columns=["table"]).sort_values(["crop", "year"])
    out.drop(columns=["table"]).to_csv(PRICE_DIR / "denmark_output_prices_all_tables.csv", index=False)
    chosen.to_csv(PRICE_DIR / "denmark_output_prices.csv", index=False)
    log(f"wrote Denmark prices n={len(chosen)} missing={int(chosen.price_per_100kg.isna().sum())}")
    return chosen


def fetch_riksbank(force: bool) -> pd.DataFrame:
    rows = []
    daily_frames = []
    for year in PRICE_YEARS:
        raw_path = RAW / f"riksbank_sekeurpmi_{year}.json"
        if raw_path.exists() and not force:
            obs = json.loads(raw_path.read_text(encoding="utf-8"))
        else:
            url = RIKSBANK_OBS.format(start=f"{year}-01-01", end=f"{year}-12-31")
            resp = SESSION.get(url, timeout=60)
            resp.raise_for_status()
            obs = resp.json()
            raw_path.write_text(json.dumps(obs, indent=2), encoding="utf-8")
        daily = pd.DataFrame(obs)
        daily["year"] = year
        daily_frames.append(daily)
        values = [parse_number(v) for v in daily["value"].tolist()]
        values = [v for v in values if v is not None]
        if not values:
            rows.append(
                {
                    "country": "Sweden",
                    "year": year,
                    "currency": "SEK",
                    "fx_local_per_eur": None,
                    "n_obs": 0,
                    "method": "No official Riksbank SEKEURPMI observations retrieved",
                    "source": "Sveriges Riksbank SWEA SEKEURPMI",
                    "source_url": RIKSBANK_OBS.format(start=f"{year}-01-01", end=f"{year}-12-31"),
                    "quote": "SEK per 1 EUR",
                }
            )
            continue
        rows.append(
            {
                "country": "Sweden",
                "year": year,
                "currency": "SEK",
                "fx_local_per_eur": sum(values) / len(values),
                "n_obs": len(values),
                "method": (
                    "Arithmetic mean of official Riksbank daily SEKEURPMI observations "
                    f"in {year}; not a separately published annual-average series"
                ),
                "source": "Sveriges Riksbank SWEA SEKEURPMI",
                "source_url": RIKSBANK_OBS.format(start=f"{year}-01-01", end=f"{year}-12-31"),
                "quote": "SEK per 1 EUR",
            }
        )
    pd.concat(daily_frames, ignore_index=True).to_csv(
        PRICE_DIR / "riksbank_sekeurpmi_daily.csv", index=False
    )
    return pd.DataFrame(rows)


def fetch_dnvala(force: bool) -> pd.DataFrame:
    raw_path = RAW / "dnvala_eur.csv"
    if raw_path.exists() and not force:
        raw = pd.read_csv(raw_path, sep=";")
    else:
        raw = _statbank_csv(
            "DNVALA",
            [
                {"code": "VALUTA", "values": ["EUR"]},
                {"code": "KURTYP", "values": ["KBH"]},
                {"code": "OPGOER", "values": ["A"]},
                {"code": "Tid", "values": [str(y) for y in PRICE_YEARS]},
            ],
        )
        raw.to_csv(raw_path, index=False, sep=";")
    rows = []
    for rec in raw.itertuples(index=False):
        per_100 = parse_number(rec.INDHOLD)
        rows.append(
            {
                "country": "Denmark",
                "year": int(rec.TID),
                "currency": "DKK",
                "fx_local_per_eur": None if per_100 is None else per_100 / 100.0,
                "n_obs": None if per_100 is None else 1,
                "method": (
                    "DNVALA annual average, DKK per 100 EUR, divided by 100 to DKK per 1 EUR"
                ),
                "source": "Statistics Denmark DNVALA / Danmarks Nationalbank",
                "source_url": "https://api.statbank.dk/v1/tableinfo/DNVALA",
                "quote": "DKK per 1 EUR",
                "published_dkk_per_100_eur": per_100,
            }
        )
    return pd.DataFrame(rows)


def write_price_panel(sweden: pd.DataFrame, denmark: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
    prices = pd.concat([sweden, denmark], ignore_index=True)
    used = prices[prices["year"].isin(PRICE_YEARS)].copy()
    used = used.merge(fx, on=["country", "year"], how="left", suffixes=("", "_fx"))
    used["price_per_kg"] = used["price_per_100kg"] / 100.0
    used["price_eur_per_100kg"] = used.apply(
        lambda r: None
        if pd.isna(r["price_per_100kg"]) or pd.isna(r["fx_local_per_eur"])
        else r["price_per_100kg"] / r["fx_local_per_eur"],
        axis=1,
    )
    used.to_csv(PRICE_DIR / "prices_used.csv", index=False)
    return used


def write_provenance(sweden: pd.DataFrame, denmark: pd.DataFrame, fx: pd.DataFrame) -> None:
    gaps = []
    for country, frame, crops in (
        ("Sweden", sweden, [m["crop"] for m in SWEDEN_PRODUCTS.values()]),
        ("Denmark", denmark, [m["crop"] for m in DENMARK_PRODUCTS.values()]),
    ):
        for crop in crops:
            for year in PRICE_YEARS:
                hit = frame[(frame.crop == crop) & (frame.year == year)]
                if hit.empty or pd.isna(hit.price_per_100kg.iloc[0]):
                    gaps.append(
                        {
                            "country": country,
                            "crop": crop,
                            "year": year,
                            "gap": "Official annual price not retrieved",
                        }
                    )
    for rec in fx.itertuples(index=False):
        if pd.isna(rec.fx_local_per_eur):
            gaps.append(
                {
                    "country": rec.country,
                    "crop": None,
                    "year": int(rec.year),
                    "gap": "Official EUR exchange rate not retrieved",
                }
            )
    payload = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "price_years_used": list(PRICE_YEARS),
        "sweden_prices": {
            "source": "Jordbruksverket JO1001L1 annual settlement prices",
            "url": JO1001_URL,
            "unit": "SEK per 100 kg",
            "years_in_table": "2015-2025",
            "quality_note": (
                "Jordbruksverket notes that some cereal prices for the latest harvest "
                "are preliminary and may be revised. 2025 is the latest published year."
            ),
            "mapping": SWEDEN_PRODUCTS,
        },
        "denmark_prices": {
            "source_2018": "Statistics Denmark LPRIS31 annual agricultural output prices",
            "source_2025": "Statistics Denmark LPRIS32 annual agricultural output prices",
            "url_2018": "https://api.statbank.dk/v1/tableinfo/LPRIS31",
            "url_2025": "https://api.statbank.dk/v1/tableinfo/LPRIS32",
            "unit": "DKK per 100 kg",
            "mapping": DENMARK_PRODUCTS,
        },
        "exchange_rates": fx.to_dict(orient="records"),
        "gaps": gaps,
        "no_imputation": "Missing official prices or rates are left missing. No FAO, futures, or news prices are used.",
    }
    (PRICE_DIR / "price_provenance.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"gaps documented: {len(gaps)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    sweden = fetch_sweden_prices(args.force)
    denmark = fetch_denmark_prices(args.force)
    fx = pd.concat([fetch_riksbank(args.force), fetch_dnvala(args.force)], ignore_index=True)
    fx.to_csv(PRICE_DIR / "exchange_rates.csv", index=False)
    write_price_panel(sweden, denmark, fx)
    write_provenance(sweden, denmark, fx)
    log("done")


if __name__ == "__main__":
    main()
