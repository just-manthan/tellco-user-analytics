import numpy as np
import pandas as pd
import pytest

from tellco import cleaning
from tellco import config as C
from tellco.data import SchemaError, load_raw, normalise_columns, save_synthetic, validate_schema


def test_synthetic_has_full_schema(raw_df):
    assert list(raw_df.columns) == C.RAW_COLUMNS
    assert len(C.RAW_COLUMNS) == 55
    assert raw_df.isna().any().any(), "synthetic data should contain missing values"


def test_normalise_columns_aliases():
    df = pd.DataFrame(columns=[" bearer id ", "YouTube DL (Bytes)", "Other UL"])
    out = normalise_columns(df)
    assert list(out.columns) == [C.BEARER_ID, "Youtube DL (Bytes)", "Other UL (Bytes)"]


def test_validate_schema_raises():
    with pytest.raises(SchemaError):
        validate_schema(pd.DataFrame({"a": [1]}))


@pytest.mark.parametrize("suffix", [".csv", ".parquet", ".xlsx"])
def test_save_and_load_roundtrip(tmp_path, suffix):
    path = save_synthetic(tmp_path / f"x{suffix}", n_sessions=60, n_users=20)
    df = load_raw(path)
    assert len(df) == 60
    validate_schema(df)


def test_load_raw_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "nope.csv")
    bad = tmp_path / "x.txt"
    bad.write_text("a")
    with pytest.raises(ValueError):
        load_raw(bad)


def test_missing_report(raw_df):
    rep = cleaning.missing_report(raw_df)
    assert set(rep.columns) == {"column", "dtype", "missing", "missing_pct"}
    assert rep["missing"].is_monotonic_decreasing
    assert rep.iloc[0]["column"] in (C.TCP_DL, C.TCP_UL)


def test_fill_missing_removes_nans_except_ids(raw_df):
    out = cleaning.fill_missing(raw_df)
    non_id = [c for c in out.columns if c not in C.ID_COLUMNS + C.DATETIME_COLUMNS]
    assert not out[non_id].isna().any().any()
    # numeric column filled with the mean
    col = C.RTT_DL
    assert np.isclose(out.loc[raw_df[col].isna(), col].iloc[0], raw_df[col].mean())
    # categorical filled with mode
    mode = raw_df[C.HANDSET_MANUFACTURER].mode().iloc[0]
    assert (out.loc[raw_df[C.HANDSET_MANUFACTURER].isna(), C.HANDSET_MANUFACTURER] == mode).all()


def test_fill_missing_options():
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0, 10.0], "c": ["a", None, "b", "b"]})
    med = cleaning.fill_missing(df, numeric_strategy="median", categorical_strategy="unknown", exclude=[])
    assert med.loc[1, "x"] == 3.0 and med.loc[1, "c"] == "unknown"
    with pytest.raises(ValueError):
        cleaning.fill_missing(df, numeric_strategy="max")
    with pytest.raises(ValueError):
        cleaning.fill_missing(df, categorical_strategy="x")


def test_outlier_mask_methods():
    s = pd.Series([1.0] * 50 + [2.0] * 50 + [1000.0])
    assert cleaning.outlier_mask(s, "zscore").sum() == 1
    assert cleaning.outlier_mask(s, "iqr", 1.5).sum() == 1
    assert not cleaning.outlier_mask(pd.Series([5.0] * 10)).any()
    with pytest.raises(ValueError):
        cleaning.outlier_mask(s, "foo")


@pytest.mark.parametrize("how", ["mean", "median", "clip"])
def test_treat_outliers(how):
    df = pd.DataFrame({"x": [1.0] * 50 + [2.0] * 50 + [1000.0]})
    out = cleaning.treat_outliers(df, ["x"], replace_with=how)
    assert out["x"].max() <= 2.0
    if how == "mean":
        assert np.isclose(out["x"].iloc[-1], 1.5)


def test_treat_outliers_bad_option():
    df = pd.DataFrame({"x": [1.0] * 50 + [1000.0]})
    with pytest.raises(ValueError):
        cleaning.treat_outliers(df, ["x"], replace_with="drop")


def test_outlier_report(raw_df):
    rep = cleaning.outlier_report(raw_df)
    assert rep["outliers"].sum() > 0


def test_clean_xdr(raw_df, clean_df):
    assert clean_df[C.MSISDN].notna().all()
    assert len(clean_df) == raw_df[C.MSISDN].notna().sum()
    for app in C.APP_NAMES:
        assert f"{app} Total (Bytes)" in clean_df
    assert "Total Data (Bytes)" in clean_df
    assert pd.api.types.is_datetime64_any_dtype(clean_df[C.START])
    no_outliers = cleaning.clean_xdr(raw_df, treat_outliers_flag=False)
    assert no_outliers[C.DURATION_MS].max() >= clean_df[C.DURATION_MS].max()
