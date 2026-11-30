"""Data loading, schema validation and a synthetic xDR generator.

The real TellCo extract (``telcom_data.xlsx``) is not committed to the repo.
Put it in ``data/raw/`` (or pass any path) and :func:`load_raw` will read it.
:func:`generate_synthetic_xdr` produces a file with the *same 55 columns* so
that tests, CI and the dashboard demo work without the confidential data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


class SchemaError(ValueError):
    """Raised when the input data is missing required columns."""


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace, map known column-name variants to canonical names and
    make mixed-type text columns consistent.

    In the real extract ``Bearer Id`` holds integers larger than int64 and
    ``Last Location Name`` mixes numbers and strings; both are cast to string
    (missing values stay missing) so the data can be cached as Parquet.
    """
    df = df.rename(columns=lambda c: str(c).strip())
    df = df.rename(columns={k: v for k, v in C.COLUMN_ALIASES.items() if k in df.columns})
    for col in (C.BEARER_ID, C.LAST_LOCATION):
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].map(lambda v: v if pd.isna(v) else str(v)).astype(object)
    return df


def validate_schema(df: pd.DataFrame, required: list[str] | None = None) -> None:
    """Raise :class:`SchemaError` if any required column is absent."""
    required = required or C.REQUIRED_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"Input data is missing required columns: {missing}")


def load_raw(path: str | Path, sheet_name: int | str = 0,
             cache_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the raw xDR extract from ``.xlsx``, ``.csv`` or ``.parquet``.

    Column names are normalised and the schema is validated.  Reading the
    53 MB Excel file takes about a minute, so when ``cache_dir`` is given a
    Parquet copy is written there and reused while the source file is unchanged.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    cache = None
    if cache_dir is not None and path.suffix.lower() != ".parquet":
        cache = Path(cache_dir) / f"{path.stem}_{int(path.stat().st_mtime)}.parquet"
        if cache.exists():
            return pd.read_parquet(cache)
    df = _read(path, sheet_name)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache, index=False)
    return df


def _read(path: Path, sheet_name) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path, sheet_name=sheet_name)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    df = normalise_columns(df)
    validate_schema(df)
    return df


# --------------------------------------------------------------------------- #
# Synthetic data
# --------------------------------------------------------------------------- #
_HANDSETS = {
    "Apple": [
        "Apple iPhone 6S (A1688)", "Apple iPhone 6 (A1586)", "Apple iPhone 7 (A1778)",
        "Apple iPhone Se (A1723)", "Apple iPhone 8 (A1905)", "Apple iPhone Xr (A2105)",
        "Apple iPhone X (A1901)", "Apple iPhone 7 Plus (A1784)",
    ],
    "Samsung": [
        "Samsung Galaxy S8 (Sm-G950F)", "Samsung Galaxy A5 Sm-A520F",
        "Samsung Galaxy J5 (Sm-J530)", "Samsung Galaxy J3 (Sm-J330)",
        "Samsung Galaxy S7 (Sm-G930X)", "Samsung Galaxy A8 (2018)",
    ],
    "Huawei": [
        "Huawei B528S-23A", "Huawei E5180", "Huawei P20 Lite Huawei Nova 3E",
        "Huawei P20", "Huawei Y6 2018", "Huawei Mate 20 Lite",
    ],
    "Xiaomi": ["Xiaomi Redmi Note 5", "Xiaomi Redmi 6A"],
    "Oppo": ["Oppo A5s", "Oppo A3s"],
    C.UNDEFINED_LABEL: [C.UNDEFINED_LABEL],
}
_MANUFACTURER_P = {"Apple": 0.40, "Samsung": 0.27, "Huawei": 0.23, "Xiaomi": 0.04,
                   "Oppo": 0.03, C.UNDEFINED_LABEL: 0.03}

# (median DL bytes, median UL bytes) per application per session
_APP_PROFILE = {
    "Social Media": (1.8e6, 3.3e4), "Google": (5.8e6, 2.1e6), "Email": (1.8e6, 4.7e5),
    "Youtube": (1.1e7, 1.1e7), "Netflix": (1.1e7, 1.1e7), "Gaming": (4.2e8, 8.3e6),
    "Other": (4.2e8, 8.3e6),
}


def generate_synthetic_xdr(n_sessions: int = 5000, n_users: int = 1500,
                           missing_rate: float = 0.02,
                           random_state: int = C.RANDOM_STATE) -> pd.DataFrame:
    """Generate a realistic xDR table with the TellCo raw schema.

    The data contain heavy-tailed volumes, missing values and outliers so that
    every cleaning step is exercised.
    """
    rng = np.random.default_rng(random_state)
    n = n_sessions

    users = rng.integers(33_600_000_000, 33_799_999_999, size=n_users)
    # A few heavy users produce many sessions (Zipf-like frequency)
    weights = rng.pareto(3.0, n_users) + 1
    msisdn = rng.choice(users, size=n, p=weights / weights.sum()).astype("float64")

    manufacturers = rng.choice(list(_MANUFACTURER_P), size=n, p=list(_MANUFACTURER_P.values()))
    handsets = np.array([rng.choice(_HANDSETS[m]) for m in manufacturers], dtype=object)

    start = pd.Timestamp("2019-04-04") + pd.to_timedelta(rng.integers(0, 26 * 24 * 3600, n), unit="s")
    dur_ms = np.round(rng.lognormal(np.log(86_400), 0.8, n)).clip(7_000, 1_860_000)
    end = start + pd.to_timedelta(dur_ms, unit="ms")

    df = pd.DataFrame({
        C.BEARER_ID: rng.integers(10**18, 10**19 - 1, n, dtype=np.uint64).astype("float64"),
        C.START: start, "Start ms": rng.integers(0, 1000, n).astype(float),
        C.END: end, "End ms": rng.integers(0, 1000, n).astype(float),
        C.DURATION_MS: dur_ms,
        C.IMSI: (msisdn + 2.0e14),
        C.MSISDN: msisdn,
        C.IMEI: rng.integers(10**13, 10**14, n).astype(float),
        C.LAST_LOCATION: [f"L{rng.integers(10**8, 10**9):X}" for _ in range(n)],
    })

    # Device quality factor: older/cheaper handsets tend to have worse experience
    quality = np.where(manufacturers == "Apple", 1.1, np.where(manufacturers == "Huawei", 0.9, 1.0))
    quality = quality * rng.lognormal(0, 0.35, n)
    df[C.RTT_DL] = (rng.lognormal(np.log(50), 0.7, n) / quality).round()
    df[C.RTT_UL] = (rng.lognormal(np.log(10), 0.9, n) / quality).round()
    df[C.TP_DL] = (rng.lognormal(np.log(4_000), 1.6, n) * quality).round()
    df[C.TP_UL] = (rng.lognormal(np.log(600), 1.4, n) * quality).round()
    df[C.TCP_DL] = rng.lognormal(np.log(5e5), 2.0, n) / quality
    df[C.TCP_UL] = rng.lognormal(np.log(2e4), 1.6, n) / quality

    for col in ["DL TP < 50 Kbps (%)", "50 Kbps < DL TP < 250 Kbps (%)",
                "250 Kbps < DL TP < 1 Mbps (%)", "DL TP > 1 Mbps (%)"]:
        df[col] = rng.integers(0, 100, n).astype(float)
    for col in ["UL TP < 10 Kbps (%)", "10 Kbps < UL TP < 50 Kbps (%)",
                "50 Kbps < UL TP < 300 Kbps (%)", "UL TP > 300 Kbps (%)"]:
        df[col] = rng.integers(0, 100, n).astype(float)
    df["HTTP DL (Bytes)"] = rng.lognormal(np.log(1e7), 2, n)
    df["HTTP UL (Bytes)"] = rng.lognormal(np.log(5e5), 2, n)
    df["Activity Duration DL (ms)"] = rng.lognormal(np.log(4e4), 1.5, n).round()
    df["Activity Duration UL (ms)"] = rng.lognormal(np.log(4e4), 1.5, n).round()
    df["Dur. (ms).1"] = dur_ms * 1000
    df[C.HANDSET_MANUFACTURER] = manufacturers
    df[C.HANDSET_TYPE] = handsets
    for col in [
        "Nb of sec with 125000B < Vol DL", "Nb of sec with 1250B < Vol UL < 6250B",
        "Nb of sec with 31250B < Vol DL < 125000B", "Nb of sec with 37500B < Vol UL",
        "Nb of sec with 6250B < Vol DL < 31250B", "Nb of sec with 6250B < Vol UL < 37500B",
        "Nb of sec with Vol DL < 6250B", "Nb of sec with Vol UL < 1250B",
    ]:
        df[col] = rng.integers(0, 300, n).astype(float)

    total_dl = np.zeros(n)
    total_ul = np.zeros(n)
    for app, (dl_med, ul_med) in _APP_PROFILE.items():
        dl_col, ul_col = C.APPLICATIONS[app]
        dl = rng.uniform(0.0, 2.0 * dl_med, n)
        ul = rng.uniform(0.0, 2.0 * ul_med, n)
        df[dl_col], df[ul_col] = dl, ul
        total_dl += dl
        total_ul += ul
    df[C.TOTAL_DL] = total_dl * rng.uniform(1.0, 1.05, n)
    df[C.TOTAL_UL] = total_ul * rng.uniform(1.0, 1.05, n)

    # Inject extreme outliers in a few numeric columns
    for col in [C.DURATION_MS, C.RTT_DL, C.TP_DL, C.TCP_DL]:
        idx = rng.choice(n, size=max(1, n // 200), replace=False)
        df.loc[idx, col] = df[col].max() * rng.uniform(5, 20, len(idx))

    # Inject missing values (identifiers too, like the real extract)
    for col in df.columns:
        if col in (C.START, C.END):
            continue
        rate = missing_rate * (25 if col in (C.TCP_DL, C.TCP_UL) else 1)
        idx = rng.random(n) < rate
        df.loc[idx, col] = np.nan

    return df[C.RAW_COLUMNS]


def save_synthetic(path: str | Path, **kwargs) -> Path:
    """Generate synthetic data and write it to ``path`` (csv/xlsx/parquet)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_xdr(**kwargs)
    if path.suffix == ".csv":
        df.to_csv(path, index=False)
    elif path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_excel(path, index=False)
    return path
