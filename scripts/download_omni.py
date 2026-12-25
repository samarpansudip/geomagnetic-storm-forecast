"""
Step 1: download NASA OMNI hourly solar wind data and geomagnetic indices.

Source: NASA Space Physics Data Facility (SPDF), "low resolution" OMNI 2 data.
One text file per year, one row per hour, 55 values per row.
Format: https://omniweb.gsfc.nasa.gov/html/ow_data.html

Run from the project folder:
    uv run python scripts/download_omni.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import requests

RAW_DIR = Path("data/raw")
PROCESSED_FILE = Path("data/processed/omni_hourly.csv")
URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat"

FIRST_YEAR = 1998  # the ACE spacecraft starts measuring the solar wind in 1998
LAST_YEAR = 2025

# The columns we keep: OMNI word number (starting at 1) -> our name, fill value.
# A "fill value" like 999.9 means "no measurement this hour".
COLUMNS = {
    1: ("year", None),
    2: ("doy", None),            # day of the year, 1 = 1 January
    3: ("hour", None),
    9: ("B", 999.9),             # magnetic field strength (nT)
    16: ("By", 999.9),           # magnetic field, By component, GSM (nT)
    17: ("Bz", 999.9),           # magnetic field, Bz component, GSM (nT). South (negative) drives storms
    23: ("temperature", 9999999.0),  # proton temperature (K)
    24: ("density", 999.9),      # proton density (per cm3)
    25: ("speed", 9999.0),       # solar wind speed (km/s)
    29: ("pressure", 99.99),     # flow pressure (nPa)
    36: ("E_field", 999.99),     # electric field (mV/m)
    39: ("kp10", 99),            # Kp index x 10 (33 means Kp = 3+)
    41: ("dst", 99999),          # Dst index (nT). Strongly negative = storm
    42: ("ae", 9999),            # AE index (nT)
    51: ("f107", 999.9),         # F10.7 solar radio flux
}


def download_year(year: int) -> Path | None:
    """Download one year file, unless we already have it."""
    path = RAW_DIR / f"omni2_{year}.dat"
    if path.exists():
        return path
    response = requests.get(URL.format(year=year), timeout=120)
    if response.status_code == 404:
        print(f"  {year}: not available yet, skipped")
        return None
    response.raise_for_status()
    path.write_bytes(response.content)
    print(f"  {year}: {len(response.content) / 1e6:.1f} MB")
    return path


def read_year(path: Path) -> pd.DataFrame:
    """Read one year file and keep only our columns, with fill values as NaN."""
    raw = pd.read_csv(path, sep=r"\s+", header=None)  # values are separated by spaces
    df = pd.DataFrame()
    for word, (name, fill) in COLUMNS.items():
        values = raw[word - 1].astype(float)  # Python counts from 0, OMNI from 1
        if fill is not None:
            values = values.mask(np.isclose(values, fill))
        df[name] = values
    return df


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading OMNI hourly data {FIRST_YEAR}-{LAST_YEAR}...")
    paths = [download_year(y) for y in range(FIRST_YEAR, LAST_YEAR + 1)]
    df = pd.concat([read_year(p) for p in paths if p is not None], ignore_index=True)

    # Build a real UTC timestamp from year + day of year + hour
    df["time"] = (
        pd.to_datetime(df["year"].astype(int).astype(str), format="%Y", utc=True)
        + pd.to_timedelta(df["doy"] - 1, unit="D")
        + pd.to_timedelta(df["hour"], unit="h")
    )
    df["kp"] = df["kp10"] / 10
    df = df.drop(columns=["year", "doy", "hour", "kp10"]).set_index("time").sort_index()

    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_FILE)

    print(f"\nSaved {PROCESSED_FILE}")
    print("Shape:", df.shape)
    print("From", df.index.min(), "to", df.index.max())
    print("\nMissing values (%):")
    print((df.isna().mean() * 100).round(1).to_string())
    print("\nHours with a storm (Kp >= 5-):", int((df["kp"] >= 4.5).sum()))
    print(df.head())


if __name__ == "__main__":
    main()
