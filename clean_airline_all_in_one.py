#!/usr/bin/env python3
"""
Single-file cleaner for the STAT 628 airline project.

What it does
------------
- Finds and cleans ONLY these required months:
    2023: 9,10,11,12
    2024: 9,10,11,12
    2025: 9,10,11
- Reads all matching monthly flight CSVs from one folder
- Merges airport timezone and elevation tables
- Parses HHMM time columns, including 2400 -> next day 00:00
- Converts local airport times to UTC
- Fixes common cross-midnight / red-eye issues
- Flags cancelled / diverted flights
- Produces:
    1) one cleaned combined parquet/csv file
    2) one manifest csv summarizing each month
Usage example
-------------
python clean_airline_all_in_one.py \
    --base_dir /mnt/data \
    --timezone_path /mnt/data/airports_timezone(1).csv \
    --elevation_path /mnt/data/airports_elevation(1).csv \
    --combined_out /mnt/data/cleaned_airlines_required_months.parquet \
    --manifest_out /mnt/data/cleaning_manifest_required_months.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional, Iterable

import numpy as np
import pandas as pd


REQUIRED_MONTHS = {
    2023: [9, 10, 11, 12],
    2024: [9, 10, 11, 12],
    2025: [9, 10, 11],
}


# ----------------------------
# Small utilities
# ----------------------------
def snake_case(name: str) -> str:
    name = re.sub(r"(?<!^)(?=[A-Z])", "_", str(name))
    name = re.sub(r"[^0-9a-zA-Z]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_").lower()
    return name


def parse_hhmm_to_offset_minutes(val) -> float:
    """Return minutes offset from midnight.
    2400 is treated as next-day 00:00 -> 1440 minutes.
    Invalid values return NaN.
    """
    if pd.isna(val):
        return np.nan

    s = str(val).strip()
    if s == "":
        return np.nan

    # Some files store as float-like strings such as "930.0"
    try:
        f = float(s)
        if np.isnan(f):
            return np.nan
        n = int(round(f))
    except Exception:
        return np.nan

    if n < 0:
        return np.nan
    if n == 2400:
        return 1440

    hh = n // 100
    mm = n % 100
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return hh * 60 + mm
    return np.nan


def build_local_naive_datetime(date_series: pd.Series, hhmm_series: pd.Series) -> pd.Series:
    date_dt = pd.to_datetime(date_series, errors="coerce")
    mins = hhmm_series.map(parse_hhmm_to_offset_minutes)
    out = date_dt + pd.to_timedelta(mins, unit="m")
    out[date_dt.isna() | mins.isna()] = pd.NaT
    return out


def local_naive_to_utc(naive_series: pd.Series, tz_series: pd.Series) -> pd.Series:
    """Convert naive local datetimes to UTC, row by row.
    This is not the fastest thing on earth, but it is robust and simple.
    """
    result = []
    for dt, tz in zip(naive_series, tz_series):
        if pd.isna(dt) or pd.isna(tz) or str(tz).strip() == "":
            result.append(pd.NaT)
            continue
        try:
            ts = pd.Timestamp(dt).tz_localize(str(tz), nonexistent="NaT", ambiguous="NaT").tz_convert("UTC").tz_localize(None)
            result.append(ts)
        except Exception:
            result.append(pd.NaT)
    return pd.Series(result, index=naive_series.index)


def choose_col(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    return None


def find_matching_file(base_dir: Path, year: int, month: int) -> Optional[Path]:
    """Accepts filenames like:
    airlines_2024_9.csv
    airlines_2024_09.csv
    airlines_2024_9(2).csv
    airlines_2024_09_copy.csv
    """
    patterns = [
        re.compile(rf"^airlines_{year}_{month}\b.*\.csv$", re.IGNORECASE),
        re.compile(rf"^airlines_{year}_{month:02d}\b.*\.csv$", re.IGNORECASE),
    ]
    matches = []
    for p in base_dir.iterdir():
        if not p.is_file():
            continue
        for pat in patterns:
            if pat.match(p.name):
                matches.append(p)
                break
    if not matches:
        return None
    # Prefer the shortest filename if multiple versions exist
    matches = sorted(matches, key=lambda x: (len(x.name), x.name))
    return matches[0]


# ----------------------------
# Airport helper tables
# ----------------------------
def load_timezone_table(path: str) -> pd.DataFrame:
    tz = pd.read_csv(path)
    tz.columns = [snake_case(c) for c in tz.columns]

    iata_col = choose_col(tz, ["iata_code", "iata", "airport", "airport_code", "code"])
    zone_col = choose_col(tz, ["iana_tz", "timezone", "time_zone", "tz", "iana_timezone"])

    if iata_col is None or zone_col is None:
        raise ValueError(
            f"Could not find airport code / timezone columns in timezone file. "
            f"Columns seen: {list(tz.columns)}"
        )

    tz = tz[[iata_col, zone_col]].copy()
    tz.columns = ["iata_code", "timezone"]
    tz["iata_code"] = tz["iata_code"].astype(str).str.strip().str.upper()
    tz["timezone"] = tz["timezone"].astype(str).str.strip()
    tz = tz.dropna(subset=["iata_code"]).drop_duplicates(subset=["iata_code"], keep="first")
    return tz


def load_elevation_table(path: str) -> pd.DataFrame:
    el = pd.read_csv(path)
    el.columns = [snake_case(c) for c in el.columns]

    iata_col = choose_col(el, ["iata_code", "iata", "airport", "airport_code", "code"])
    elev_col = choose_col(el, ["elevation_ft", "elevation", "elevation_feet"])

    if iata_col is None or elev_col is None:
        raise ValueError(
            f"Could not find airport code / elevation columns in elevation file. "
            f"Columns seen: {list(el.columns)}"
        )

    el = el[[iata_col, elev_col]].copy()
    el.columns = ["iata_code", "elevation_ft"]
    el["iata_code"] = el["iata_code"].astype(str).str.strip().str.upper()
    el["elevation_ft"] = pd.to_numeric(el["elevation_ft"], errors="coerce")
    el = el.dropna(subset=["iata_code"]).drop_duplicates(subset=["iata_code"], keep="first")
    return el


# ----------------------------
# Core cleaning for one month
# ----------------------------
def clean_single_flight_file(
    flights_path: str,
    timezone_df: pd.DataFrame,
    elevation_df: pd.DataFrame,
    add_source_file: bool = True,
) -> pd.DataFrame:
    df = pd.read_csv(flights_path, low_memory=False)
    df.columns = [snake_case(c) for c in df.columns]

    # Standardize common string columns
    for c in ["origin", "dest", "reporting_airline", "op_unique_carrier", "tail_num", "cancellation_code"]:
        if c in df.columns:
            df[c] = df[c].astype(str).replace({"nan": np.nan}).str.strip().str.upper()

    # Dates
    if "flight_date" not in df.columns:
        raise ValueError(f"{flights_path} does not contain flight_date after renaming.")
    df["flight_date"] = pd.to_datetime(df["flight_date"], errors="coerce")

    # Ensure year/month exist
    if "year" not in df.columns:
        df["year"] = df["flight_date"].dt.year
    if "month" not in df.columns:
        df["month"] = df["flight_date"].dt.month

    # Core local naive datetimes
    for src_col, out_col in [
        ("crs_dep_time", "sched_dep_local_naive"),
        ("dep_time", "actual_dep_local_naive"),
        ("crs_arr_time", "sched_arr_local_naive"),
        ("arr_time", "actual_arr_local_naive"),
    ]:
        if src_col in df.columns:
            df[out_col] = build_local_naive_datetime(df["flight_date"], df[src_col])
        else:
            df[out_col] = pd.NaT

    # Cross-midnight departure fix:
    # If actual departure looks >12h earlier than scheduled departure, push actual departure by 1 day.
    dep_mask = (
        df["actual_dep_local_naive"].notna()
        & df["sched_dep_local_naive"].notna()
        & ((df["actual_dep_local_naive"] - df["sched_dep_local_naive"]).dt.total_seconds() / 3600 < -12)
    )
    df.loc[dep_mask, "actual_dep_local_naive"] = df.loc[dep_mask, "actual_dep_local_naive"] + pd.Timedelta(days=1)

    # Merge timezone and elevation twice, for origin and destination
    if "origin" not in df.columns or "dest" not in df.columns:
        raise ValueError(f"{flights_path} must contain origin and dest columns.")

    df["origin"] = df["origin"].astype(str).str.strip().str.upper()
    df["dest"] = df["dest"].astype(str).str.strip().str.upper()

    origin_tz = timezone_df.rename(columns={"iata_code": "origin", "timezone": "origin_timezone"})
    dest_tz = timezone_df.rename(columns={"iata_code": "dest", "timezone": "dest_timezone"})
    origin_el = elevation_df.rename(columns={"iata_code": "origin", "elevation_ft": "origin_elevation_ft"})
    dest_el = elevation_df.rename(columns={"iata_code": "dest", "elevation_ft": "dest_elevation_ft"})

    df = df.merge(origin_tz, on="origin", how="left")
    df = df.merge(dest_tz, on="dest", how="left")
    df = df.merge(origin_el, on="origin", how="left")
    df = df.merge(dest_el, on="dest", how="left")

    # UTC conversion
    df["sched_dep_utc"] = local_naive_to_utc(df["sched_dep_local_naive"], df["origin_timezone"])
    df["actual_dep_utc"] = local_naive_to_utc(df["actual_dep_local_naive"], df["origin_timezone"])
    df["sched_arr_utc"] = local_naive_to_utc(df["sched_arr_local_naive"], df["dest_timezone"])
    df["actual_arr_utc"] = local_naive_to_utc(df["actual_arr_local_naive"], df["dest_timezone"])

    # Red-eye / cross-midnight arrival fix:
    # If arrival UTC is before departure UTC, push arrival local time by one day then reconvert.
    sched_arr_fix_mask = (
        df["sched_arr_utc"].notna()
        & df["sched_dep_utc"].notna()
        & (df["sched_arr_utc"] < df["sched_dep_utc"])
    )
    if sched_arr_fix_mask.any():
        tmp = df.loc[sched_arr_fix_mask, "sched_arr_local_naive"] + pd.Timedelta(days=1)
        df.loc[sched_arr_fix_mask, "sched_arr_local_naive"] = tmp
        df.loc[sched_arr_fix_mask, "sched_arr_utc"] = local_naive_to_utc(
            df.loc[sched_arr_fix_mask, "sched_arr_local_naive"],
            df.loc[sched_arr_fix_mask, "dest_timezone"],
        )

    actual_arr_fix_mask = (
        df["actual_arr_utc"].notna()
        & df["actual_dep_utc"].notna()
        & (df["actual_arr_utc"] < df["actual_dep_utc"])
    )
    if actual_arr_fix_mask.any():
        tmp = df.loc[actual_arr_fix_mask, "actual_arr_local_naive"] + pd.Timedelta(days=1)
        df.loc[actual_arr_fix_mask, "actual_arr_local_naive"] = tmp
        df.loc[actual_arr_fix_mask, "actual_arr_utc"] = local_naive_to_utc(
            df.loc[actual_arr_fix_mask, "actual_arr_local_naive"],
            df.loc[actual_arr_fix_mask, "dest_timezone"],
        )

    # Flags
    df["is_cancelled"] = pd.to_numeric(df.get("cancelled"), errors="coerce").fillna(0).astype(int)
    df["is_diverted"] = pd.to_numeric(df.get("diverted"), errors="coerce").fillna(0).astype(int)
    df["usable_for_dep_model"] = (df["is_cancelled"] == 0).astype(int)
    df["usable_for_arr_model"] = ((df["is_cancelled"] == 0) & (df["is_diverted"] == 0)).astype(int)

    # Numeric cleanup
    for c in [
        "dep_delay", "arr_delay", "taxi_out", "taxi_in", "air_time",
        "actual_elapsed_time", "crs_elapsed_time", "distance",
        "carrier_delay", "weather_delay", "nas_delay", "security_delay", "late_aircraft_delay"
    ]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in ["taxi_out", "taxi_in", "air_time", "actual_elapsed_time", "crs_elapsed_time", "distance"]:
        if c in df.columns:
            df.loc[df[c] < 0, c] = np.nan

    # Delay reason cleanup: for non-cancelled and non-diverted flights, NA often means 0
    delay_reason_cols = ["carrier_delay", "weather_delay", "nas_delay", "security_delay", "late_aircraft_delay"]
    existing_delay_cols = [c for c in delay_reason_cols if c in df.columns]
    ok_reason_mask = (df["is_cancelled"] == 0) & (df["is_diverted"] == 0)
    for c in existing_delay_cols:
        df.loc[ok_reason_mask & df[c].isna(), c] = 0

    # Cancellation code only meaningful for cancelled flights
    if "cancellation_code" in df.columns:
        df.loc[df["is_cancelled"] == 0, "cancellation_code"] = np.nan

    # Modeling helpers
    if "dep_delay" in df.columns:
        df["dep_delay_min"] = df["dep_delay"]
        df["is_dep_delayed"] = (df["dep_delay_min"] > 0).astype("Int64")
    else:
        df["dep_delay_min"] = np.nan
        df["is_dep_delayed"] = pd.Series([pd.NA] * len(df), dtype="Int64")

    if "arr_delay" in df.columns:
        df["arr_delay_min"] = df["arr_delay"]
        df["is_arr_delayed"] = (df["arr_delay_min"] > 0).astype("Int64")
    else:
        df["arr_delay_min"] = np.nan
        df["is_arr_delayed"] = pd.Series([pd.NA] * len(df), dtype="Int64")

    df["route"] = df["origin"].fillna("") + "_" + df["dest"].fillna("")

    # UTC-based elapsed checks
    if "sched_dep_utc" in df.columns and "sched_arr_utc" in df.columns:
        df["sched_elapsed_from_utc_min"] = (
            (df["sched_arr_utc"] - df["sched_dep_utc"]).dt.total_seconds() / 60
        )
    else:
        df["sched_elapsed_from_utc_min"] = np.nan

    if "actual_dep_utc" in df.columns and "actual_arr_utc" in df.columns:
        df["actual_elapsed_from_utc_min"] = (
            (df["actual_arr_utc"] - df["actual_dep_utc"]).dt.total_seconds() / 60
        )
    else:
        df["actual_elapsed_from_utc_min"] = np.nan

    if "crs_elapsed_time" in df.columns:
        diff = (df["sched_elapsed_from_utc_min"] - df["crs_elapsed_time"]).abs()
        df["bad_sched_elapsed_flag"] = ((diff > 60) & diff.notna()).astype(int)
    else:
        df["bad_sched_elapsed_flag"] = 0

    if "actual_elapsed_time" in df.columns:
        diff = (df["actual_elapsed_from_utc_min"] - df["actual_elapsed_time"]).abs()
        df["bad_actual_elapsed_flag"] = ((diff > 60) & diff.notna()).astype(int)
    else:
        df["bad_actual_elapsed_flag"] = 0

    if add_source_file:
        df["source_file"] = Path(flights_path).name

    return df


# ----------------------------
# Orchestrator
# ----------------------------
def clean_required_months_all_in_one(
    base_dir: str,
    timezone_path: str,
    elevation_path: str,
    combined_out: str,
    manifest_out: str,
    output_format: Optional[str] = None,
    add_source_file: bool = True,
) -> pd.DataFrame:
    base = Path(base_dir)
    if not base.exists():
        raise FileNotFoundError(f"base_dir not found: {base_dir}")

    timezone_df = load_timezone_table(timezone_path)
    elevation_df = load_elevation_table(elevation_path)

    cleaned_parts = []
    manifest_rows = []

    for year, months in REQUIRED_MONTHS.items():
        for month in months:
            file_path = find_matching_file(base, year, month)
            if file_path is None:
                raise FileNotFoundError(
                    f"Could not find required file for {year}-{month:02d} in {base_dir}. "
                    f"Expected something like airlines_{year}_{month}.csv"
                )

            df = clean_single_flight_file(
                flights_path=str(file_path),
                timezone_df=timezone_df,
                elevation_df=elevation_df,
                add_source_file=add_source_file,
            )
            cleaned_parts.append(df)

            manifest_rows.append({
                "year": year,
                "month": month,
                "input_file": file_path.name,
                "rows": len(df),
                "cols": df.shape[1],
                "cancelled_n": int(df["is_cancelled"].sum()) if "is_cancelled" in df.columns else np.nan,
                "diverted_n": int(df["is_diverted"].sum()) if "is_diverted" in df.columns else np.nan,
                "usable_for_dep_model_n": int(df["usable_for_dep_model"].sum()) if "usable_for_dep_model" in df.columns else np.nan,
                "usable_for_arr_model_n": int(df["usable_for_arr_model"].sum()) if "usable_for_arr_model" in df.columns else np.nan,
                "missing_origin_timezone_n": int(df["origin_timezone"].isna().sum()) if "origin_timezone" in df.columns else np.nan,
                "missing_dest_timezone_n": int(df["dest_timezone"].isna().sum()) if "dest_timezone" in df.columns else np.nan,
                "missing_origin_elevation_n": int(df["origin_elevation_ft"].isna().sum()) if "origin_elevation_ft" in df.columns else np.nan,
                "missing_dest_elevation_n": int(df["dest_elevation_ft"].isna().sum()) if "dest_elevation_ft" in df.columns else np.nan,
                "bad_sched_elapsed_flag_n": int(df["bad_sched_elapsed_flag"].sum()) if "bad_sched_elapsed_flag" in df.columns else np.nan,
                "bad_actual_elapsed_flag_n": int(df["bad_actual_elapsed_flag"].sum()) if "bad_actual_elapsed_flag" in df.columns else np.nan,
            })

    combined = pd.concat(cleaned_parts, axis=0, ignore_index=True)
    manifest = pd.DataFrame(manifest_rows).sort_values(["year", "month"]).reset_index(drop=True)

    manifest_path = Path(manifest_out)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)

    combined_path = Path(combined_out)
    combined_path.parent.mkdir(parents=True, exist_ok=True)

    fmt = output_format
    if fmt is None:
        if combined_path.suffix.lower() == ".parquet":
            fmt = "parquet"
        elif combined_path.suffix.lower() == ".csv":
            fmt = "csv"
        else:
            fmt = "parquet"

    if fmt == "parquet":
        if combined_path.suffix.lower() != ".parquet":
            combined_path = combined_path.with_suffix(".parquet")
        combined.to_parquet(combined_path, index=False)
    elif fmt == "csv":
        if combined_path.suffix.lower() != ".csv":
            combined_path = combined_path.with_suffix(".csv")
        combined.to_csv(combined_path, index=False)
    else:
        raise ValueError("output_format must be 'parquet' or 'csv'.")

    print(f"Saved combined cleaned data to: {combined_path}")
    print(f"Saved manifest to: {manifest_path}")
    print(f"Combined shape: {combined.shape}")
    return combined


def main():
    parser = argparse.ArgumentParser(description="Clean all required airline project months in one script.")
    parser.add_argument("--base_dir", required=True, help="Folder containing all monthly airline CSV files.")
    parser.add_argument("--timezone_path", required=True, help="Path to airports timezone CSV.")
    parser.add_argument("--elevation_path", required=True, help="Path to airports elevation CSV.")
    parser.add_argument("--combined_out", required=True, help="Where to save the combined cleaned dataset.")
    parser.add_argument("--manifest_out", required=True, help="Where to save the per-month manifest CSV.")
    parser.add_argument("--output_format", default=None, choices=["parquet", "csv", None], help="Output format.")
    parser.add_argument("--no_source_file", action="store_true", help="Do not add source_file column.")
    args = parser.parse_args()

    clean_required_months_all_in_one(
        base_dir=args.base_dir,
        timezone_path=args.timezone_path,
        elevation_path=args.elevation_path,
        combined_out=args.combined_out,
        manifest_out=args.manifest_out,
        output_format=args.output_format,
        add_source_file=not args.no_source_file,
    )



if __name__ == "__main__":
    # IDLE / direct Run friendly defaults.
    # Put this script in the same folder as your monthly airline CSV files,
    # airports_timezone.csv, and airports_elevation.csv.
    script_dir = Path(__file__).resolve().parent

    clean_required_months_all_in_one(
        base_dir=str(script_dir),
        timezone_path=str(script_dir / "airports_timezone.csv"),
        elevation_path=str(script_dir / "airports_elevation.csv"),
        combined_out=str(script_dir / "cleaned_airlines_required_months.csv"),
        manifest_out=str(script_dir / "cleaning_manifest_required_months.csv"),
        output_format="csv",
        add_source_file=True,
    )
