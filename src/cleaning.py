"""Row-level cleaning, feature engineering and input validation.

Everything in this module is *stateless* (no statistics are learned from data),
so it is safe to apply before the train/test split and identically at inference.
Learned steps (imputation, scaling, encoding) live in the sklearn pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import INPUT_COLUMNS, RAW_COLUMNS, REFERENCE_YEAR

UNKNOWN_TOKENS = {"", "unknown", "unknown payment", "nan", "none", "null", "n/a", "na", "-"}

# Scraping artefacts that appear in the City column instead of a real city.
JUNK_CITIES = {
    "(View phone number)", "About EMPG", "Only in Villas For Sale",
    "Only in Apartments & Duplex for Sale", "Only in Vacation Homes for Sale",
}

TYPE_FIX = {
    "standalone villa": "Stand Alone Villa", "stand alone villa": "Stand Alone Villa",
    "twin house": "Twin House", "town house": "Town House", "apartment": "Apartment",
    "chalet": "Chalet", "duplex": "Duplex", "penthouse": "Penthouse", "studio": "Studio",
}
TYPE_GROUP = {
    "Apartment": "Apartment", "Studio": "Apartment", "Duplex": "Apartment", "Penthouse": "Apartment",
    "Chalet": "Chalet", "Stand Alone Villa": "Villa", "Twin House": "Villa", "Town House": "Villa",
}

REGIONS = {
    "East Cairo": [
        "New Cairo - El Tagamoa", "Madinaty", "Shorouk City", "Rehab City", "Nasr City",
        "Mostakbal City", "Obour City", "Heliopolis", "New Heliopolis", "Katameya", "Badr City",
        "Mokattam", "Sheraton", "New Nozha", "Almazah", "Ain Shams", "Helmeyat El Zaytoun",
        "Hadayek al-Kobba", "Abasiya", "Salam City", "Matareya", "10th of Ramadan", "Nakheel",
    ],
    "New Capital": ["New Capital City"],
    "West Cairo (Giza)": [
        "Sheikh Zayed", "6th of October", "Hadayek 6th of October", "Hadayek al-Ahram", "Haram",
        "Faisal", "Faisal District", "Mohandessin", "Dokki", "Agouza", "Giza District", "Imbaba",
        "Warraq", "Boulaq Dakrour", "Kit Kat", "Abu Rawash", "Markaz al-Giza", "Sadat",
    ],
    "Central/South Cairo": [
        "Maadi", "Zahraa Al Maadi", "Zamalek", "Garden City", "Downtown Cairo", "Al Manial",
        "Helwan", "15 May City", "Sayeda Zeinab", "El Fostat", "Dar al-Salaam", "Masr al-Kadema",
        "Shubra", "Rod al-Farag", "Boulaq", "Ramses + Ramses Extension", "Tura", "Qasr al-Nil",
        "Hadayek Helwan", "Sharabeya", "Darb al-Ahmar", "Ataba", "Attarin", "Zawya al-Hamra",
        "Ezbet El Nakhl", "Shubra al-Khaimah", "Khosous", "Khanka", "Qalyub", "Qanater al-Khairia",
        "Ard El Lewa", "Saft El Laban",
    ],
    "North Coast": ["North Coast", "Alamein", "Marsa Matrouh", "Dabaa"],
    "Red Sea & Sinai": [
        "Ain Sukhna", "Hurghada", "Gouna", "Sahl Hasheesh", "Sharm al-Sheikh", "Ras Sedr",
        "Safaga",
    ],
}
ALEXANDRIA = [
    "Smoha", "Agami", "Borg al-Arab", "Sidi Beshr", "Laurent", "Miami", "Moharam Bik", "Glim",
    "Mandara", "Kafr Abdo", "Seyouf", "Asafra", "Roushdy", "Saba Pasha", "Maamoura", "Zezenia",
    "Amreya", "Abu Talat", "San Stefano", "Bolkly", "Al Ibrahimiyyah", "Stanley", "Camp Caesar",
    "Gianaclis", "Hammam", "Sporting", "Fleming", "Sidi Gaber", "Cleopatra", "Maryotaya",
    "Bahray - Anfoshy", "Azarita", "Manshiyya", "Montazah", "Bacchus", "Al Hadrah", "Shatby",
    "Al Amiriyyah", "Abu Qir", "Victoria", "Kabbary", "Raml Station", "Schutz", "Dhahria",
    "Awayed", "Gomrok", "El Max", "Bella", "Mansuriyya", "Wardian", "Sharq District",
    "Moharam Bek",
]
REGIONS["Alexandria"] = ALEXANDRIA
CITY_TO_REGION = {c.lower(): r for r, cities in REGIONS.items() for c in cities}


def _to_nan(s: pd.Series) -> pd.Series:
    """Strip text and convert the dataset's many spellings of 'unknown' to NaN."""
    s = s.astype("string").str.strip()
    return s.mask(s.str.lower().isin(UNKNOWN_TOKENS))


def _to_number(s: pd.Series) -> pd.Series:
    s = _to_nan(s).str.replace(",", "", regex=False).str.replace("+", "", regex=False)
    return pd.to_numeric(s, errors="coerce").astype("float64")


def _level_to_num(s: pd.Series) -> pd.Series:
    s = _to_nan(s)
    mapped = s.str.lower().map({"ground": "0", "highest": "11", "10+": "10"}).fillna(s)
    return pd.to_numeric(mapped, errors="coerce").astype("float64")


def _delivery(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Split Delivery_Date into a status category and years until delivery."""
    s = _to_nan(s).str.lower()
    year = pd.to_numeric(s.where(s.str.fullmatch(r"\d{4}", na=False)), errors="coerce").astype("float64")
    years = (year - REFERENCE_YEAR).clip(lower=0)
    is_ = lambda v: (s == v).fillna(False).astype(bool)
    years = years.mask(is_("ready to move"), 0.0)
    years = years.mask(is_("within 6 months"), 0.5)
    years = years.mask(is_("soon"), 1.0)
    status = pd.Series(None, index=s.index, dtype=object)
    status[years == 0] = "Ready"
    status[(years > 0) & (years <= 1)] = "Within 1 year"
    status[years > 1] = "Off-plan"
    return status, years


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types and inconsistent spellings; mark invalid values as missing."""
    out = df.copy()
    for col in RAW_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan

    t = _to_nan(out["Type"]).str.lower()
    out["Type"] = t.map(TYPE_FIX).where(t.notna())
    for col in ["Furnished", "Payment_Option", "Delivery_Term", "Compound", "City", "Delivery_Date", "Level"]:
        out[col] = _to_nan(out[col])
    out["Furnished"] = out["Furnished"].str.capitalize()
    out.loc[out["City"].isin(JUNK_CITIES), "City"] = np.nan

    for col in ["Price", "Bedrooms", "Bathrooms", "Area"]:
        out[col] = _to_number(out[col])
    # Physically impossible values become missing (they are data-entry errors, not outliers).
    out.loc[(out["Area"] < 25) | (out["Area"] > 5000), "Area"] = np.nan
    out.loc[(out["Bedrooms"] < 0) | (out["Bedrooms"] > 20), "Bedrooms"] = np.nan
    out.loc[(out["Bathrooms"] < 0) | (out["Bathrooms"] > 20), "Bathrooms"] = np.nan

    out["Level_Num"] = _level_to_num(out["Level"])
    out.loc[(out["Level_Num"] < 0) | (out["Level_Num"] > 60), "Level_Num"] = np.nan
    out["Delivery_Status"], out["Years_To_Delivery"] = _delivery(out["Delivery_Date"])
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Domain features. Uses only input columns, never the price."""
    out = df.copy()
    out["Total_Rooms"] = out["Bedrooms"] + out["Bathrooms"]
    out["Area_Per_Room"] = out["Area"] / out["Bedrooms"].clip(lower=1)
    out["Bath_Per_Bed"] = out["Bathrooms"] / out["Bedrooms"].clip(lower=1)
    out["Log_Area"] = np.log1p(out["Area"])
    out["Type_Group"] = out["Type"].map(TYPE_GROUP)
    out["Region"] = out["City"].str.lower().map(CITY_TO_REGION)
    out.loc[out["City"].notna() & out["Region"].isna(), "Region"] = "Other Governorates"
    comp = out["Compound"].astype("string")
    out["Is_Compound"] = pd.Series(None, index=out.index, dtype=object)
    out.loc[comp.notna() & (comp.str.lower() == "not in compound"), "Is_Compound"] = "No"
    out.loc[comp.notna() & (comp.str.lower() != "not in compound"), "Is_Compound"] = "Yes"
    return out


def _plain_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Use object/float columns with np.nan (sklearn does not accept pd.NA)."""
    out = df.copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.StringDtype) or out[col].dtype == object:
            out[col] = out[col].astype(object).where(out[col].notna(), np.nan)
    return out


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """standardize + add_features: the full stateless preparation."""
    return _plain_dtypes(add_features(standardize(df)))


def clean_training_data(raw: pd.DataFrame, min_price: float = 100_000):
    """Clean the raw file for training. Returns (clean_df, audit_rows)."""
    audit = [("Raw file", len(raw), "")]
    df = raw.copy()
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]

    df = df.drop_duplicates()
    audit.append(("Drop exact duplicate rows", len(df), "identical listings scraped twice"))

    df = standardize(df)
    inputs_missing = df[["Type", "Bedrooms", "Bathrooms", "Area", "City"]].isna().all(axis=1)
    df = df[~inputs_missing]
    audit.append(("Drop rows with no property information", len(df), "all key inputs 'Unknown'"))

    df = df[df["Price"].notna()]
    audit.append(("Drop rows with missing target (Price)", len(df), "cannot train or evaluate"))

    df = df[df["Price"] >= min_price]
    audit.append((f"Drop invalid prices < {min_price:,.0f} EGP", len(df),
                  "rent / down-payment amounts posted as sale prices"))

    df = _plain_dtypes(add_features(df))
    df = df.drop_duplicates(subset=INPUT_COLUMNS + ["Price"])
    audit.append(("Drop duplicates after standardising spellings", len(df), "e.g. 'Twin house' vs 'Twin House'"))
    return df.reset_index(drop=True), pd.DataFrame(audit, columns=["step", "rows", "reason"])


def fit_price_reference(train: pd.DataFrame) -> dict:
    """Median price per m² per (Region, Type_Group), learned on the TRAINING split only."""
    ppm2 = train["Price"] / train["Area"]
    groups = ppm2.groupby([train["Region"].fillna("?"), train["Type_Group"].fillna("?")]).median()
    return {"groups": {f"{r}|{t}": float(v) for (r, t), v in groups.items()}, "global": float(ppm2.median())}


def invalid_price_mask(df: pd.DataFrame, ref: dict, low: float = 0.3, high: float = 5.0) -> pd.Series:
    """Listings whose price is not a full sale price.

    Price per m² shows a second peak exactly ~10x below the main one: many sellers typed the
    down-payment (typically 5-15%) instead of the total price. A listing priced below `low` x the
    median price per m² of comparable listings (same region and property group), or above `high` x
    (an extra zero), is an invalid label. Listings without Area cannot be checked and are kept.
    """
    key = df["Region"].fillna("?") + "|" + df["Type_Group"].fillna("?")
    med = key.map(ref["groups"]).fillna(ref["global"])
    ratio = (df["Price"] / df["Area"]) / med
    return ratio.notna() & ((ratio < low) | (ratio > high))


# --------------------------------------------------------------------------- inference input
NUMERIC_INPUTS = ["Bedrooms", "Bathrooms", "Area"]


def validate_input(df: pd.DataFrame, known_categories: dict | None = None):
    """Validate user input (form or CSV) before prediction.

    Returns (prepared_df, errors, warnings). `errors` are fatal for the whole input,
    row-level problems are reported as warnings and handled by imputation.
    """
    errors, warnings = [], []
    if df is None or len(df) == 0:
        return None, ["The input has no rows."], warnings

    # Match columns case/space-insensitively, so reordered or re-cased headers work.
    lookup = {c.lower().replace(" ", "_").strip(): c for c in df.columns}
    rename = {}
    for col in INPUT_COLUMNS:
        key = col.lower()
        if key in lookup:
            rename[lookup[key]] = col
    df = df.rename(columns=rename)
    present = [c for c in INPUT_COLUMNS if c in df.columns]
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if len(present) < 3:
        errors.append(
            "Could not find the expected columns. Required headers: " + ", ".join(INPUT_COLUMNS))
        return None, errors, warnings
    if missing:
        warnings.append(f"Missing columns treated as unknown: {', '.join(missing)}.")
    extra = [c for c in df.columns if c not in INPUT_COLUMNS and c != "Price"]
    if extra:
        warnings.append(f"Ignored extra columns: {', '.join(map(str, extra))}.")

    data = df[present].copy()
    for col in missing:
        data[col] = np.nan

    for col in NUMERIC_INPUTS:
        raw = data[col]
        parsed = _to_number(raw.astype("string"))
        bad = raw.notna() & parsed.isna() & ~raw.astype("string").str.strip().str.lower().isin(UNKNOWN_TOKENS)
        if bad.any():
            warnings.append(f"{col}: {int(bad.sum())} non-numeric value(s) treated as missing "
                            f"(rows {', '.join(str(i + 1) for i in bad[bad].index[:5])}).")

    prepared = prepare(data)
    raw_type = _to_nan(data["Type"].astype("string"))
    bad_type = raw_type.notna() & prepared["Type"].isna()
    if bad_type.any():
        warnings.append(f"Type: unrecognised value(s) {', '.join(sorted(set(raw_type[bad_type]))[:5])} "
                        "— treated as unknown. Valid: " + ", ".join(sorted(set(TYPE_FIX.values()))) + ".")
    for col, lo, hi in [("Area", 25, 5000), ("Bedrooms", 0, 20), ("Bathrooms", 0, 20)]:
        raw_num = _to_number(data[col].astype("string"))
        out_of_range = raw_num.notna() & ((raw_num < lo) | (raw_num > hi))
        if out_of_range.any():
            warnings.append(f"{col}: {int(out_of_range.sum())} value(s) outside {lo}–{hi} "
                            "treated as missing.")

    if known_categories:
        for col, known in known_categories.items():
            if col not in prepared.columns:
                continue
            vals = prepared[col].dropna().astype(str)
            unknown = sorted(set(vals) - set(known))
            if unknown:
                warnings.append(f"{col}: unseen value(s) {', '.join(unknown[:5])}"
                                f"{' …' if len(unknown) > 5 else ''} — handled as 'other/unknown'.")

    empty = prepared[["Type", "Bedrooms", "Bathrooms", "Area", "City"]].isna().all(axis=1)
    if empty.all():
        errors.append("No row contains usable property information (Type, rooms, Area or City).")
    elif empty.any():
        warnings.append(f"{int(empty.sum())} row(s) have almost no information; "
                        "their predictions will be unreliable.")
    return prepared, errors, warnings
