"""Reusable data-preparation and cleaning utilities.

The task brief asks that missing values and outliers be *replaced with the
mean* (or the mode for categorical variables) of the corresponding column.
All functions are pure (they return a new DataFrame) so they can be chained
and unit-tested.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from . import config as C


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage of missing values per column, sorted descending."""
    n_missing = df.isna().sum()
    report = pd.DataFrame({
        "column": n_missing.index,
        "dtype": df.dtypes.astype(str).values,
        "missing": n_missing.values,
        "missing_pct": (n_missing.values / max(len(df), 1) * 100).round(2),
    })
    return report.sort_values("missing", ascending=False).reset_index(drop=True)


def drop_missing_ids(df: pd.DataFrame, id_cols: Iterable[str] = (C.MSISDN,)) -> pd.DataFrame:
    """Drop rows whose identifier is missing – an ID cannot be imputed."""
    return df.dropna(subset=list(id_cols)).reset_index(drop=True)


def convert_datetimes(df: pd.DataFrame, cols: Iterable[str] = C.DATETIME_COLUMNS) -> pd.DataFrame:
    """Parse date/time columns; unparsable values become ``NaT``."""
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce")
    return out


def numeric_columns(df: pd.DataFrame, exclude: Iterable[str] = C.ID_COLUMNS) -> list[str]:
    """Numeric columns excluding identifier columns."""
    exclude = set(exclude)
    return [c for c in df.select_dtypes(include="number").columns if c not in exclude]


def fill_missing(df: pd.DataFrame, numeric_strategy: str = "mean",
                 categorical_strategy: str = "mode",
                 exclude: Iterable[str] = C.ID_COLUMNS) -> pd.DataFrame:
    """Impute numeric columns with the mean/median and categoricals with the mode."""
    if numeric_strategy not in {"mean", "median"}:
        raise ValueError("numeric_strategy must be 'mean' or 'median'")
    if categorical_strategy not in {"mode", "unknown"}:
        raise ValueError("categorical_strategy must be 'mode' or 'unknown'")
    out = df.copy()
    exclude = set(exclude)
    for col in numeric_columns(out, exclude):
        if out[col].isna().any():
            value = out[col].mean() if numeric_strategy == "mean" else out[col].median()
            out[col] = out[col].fillna(0 if pd.isna(value) else value)
    obj_cols = [c for c in out.columns
                if c not in exclude
                and not pd.api.types.is_numeric_dtype(out[c])
                and not pd.api.types.is_datetime64_any_dtype(out[c])
                and not pd.api.types.is_bool_dtype(out[c])]
    for col in obj_cols:
        if out[col].isna().any():
            if categorical_strategy == "mode" and out[col].notna().any():
                fill = out[col].mode(dropna=True).iloc[0]
            else:
                fill = "unknown"
            out[col] = out[col].fillna(fill)
    return out


def outlier_mask(series: pd.Series, method: str = "zscore", threshold: float = 3.0) -> pd.Series:
    """Boolean mask of outliers using z-score (``|z| > threshold``) or IQR rule."""
    s = series.astype(float)
    if method == "zscore":
        std = s.std(ddof=0)
        if std == 0 or np.isnan(std):
            return pd.Series(False, index=s.index)
        return ((s - s.mean()) / std).abs() > threshold
    if method == "iqr":
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        return (s < q1 - threshold * iqr) | (s > q3 + threshold * iqr)
    raise ValueError("method must be 'zscore' or 'iqr'")


def treat_outliers(df: pd.DataFrame, cols: Iterable[str] | None = None, method: str = "zscore",
                   threshold: float = 3.0, replace_with: str = "mean") -> pd.DataFrame:
    """Replace outliers with the column mean (computed on the non-outlier values)
    or median.  ``replace_with='clip'`` caps them at the boundary instead."""
    out = df.copy()
    cols = list(cols) if cols is not None else numeric_columns(out)
    for col in cols:
        mask = outlier_mask(out[col], method=method, threshold=threshold)
        if not mask.any():
            continue
        clean = out.loc[~mask, col]
        if replace_with == "mean":
            out[col] = out[col].astype(float).mask(mask, clean.mean())
        elif replace_with == "median":
            out[col] = out[col].astype(float).mask(mask, clean.median())
        elif replace_with == "clip":
            out[col] = out[col].clip(clean.min(), clean.max())
        else:
            raise ValueError("replace_with must be 'mean', 'median' or 'clip'")
    return out


def outlier_report(df: pd.DataFrame, cols: Iterable[str] | None = None,
                   method: str = "zscore", threshold: float = 3.0) -> pd.DataFrame:
    """Number of outliers per numeric column."""
    cols = list(cols) if cols is not None else numeric_columns(df)
    rows = [{"column": c, "outliers": int(outlier_mask(df[c].dropna(), method, threshold).sum())}
            for c in cols]
    rep = pd.DataFrame(rows, columns=["column", "outliers"])
    rep["outlier_pct"] = (rep["outliers"] / max(len(df), 1) * 100).round(2)
    return rep.sort_values("outliers", ascending=False).reset_index(drop=True)


def add_total_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``<App> Total (Bytes)`` per application and ``Total Data (Bytes)``."""
    out = df.copy()
    for app, (dl, ul) in C.APPLICATIONS.items():
        out[f"{app} Total (Bytes)"] = out[dl] + out[ul]
    out["Total Data (Bytes)"] = out[C.TOTAL_DL] + out[C.TOTAL_UL]
    return out


def clean_xdr(df: pd.DataFrame, outlier_method: str = "zscore", threshold: float = 3.0,
              treat_outliers_flag: bool = True) -> pd.DataFrame:
    """End-to-end cleaning pipeline used by every analysis task.

    1. parse date columns
    2. drop rows without a customer number (MSISDN)
    3. impute numeric columns with the mean, categoricals with the mode
    4. replace outliers with the column mean
    5. add per-application and overall total-volume columns
    """
    out = convert_datetimes(df)
    out = drop_missing_ids(out)
    out = fill_missing(out)
    if treat_outliers_flag:
        out = treat_outliers(out, method=outlier_method, threshold=threshold)
    return add_total_columns(out)
