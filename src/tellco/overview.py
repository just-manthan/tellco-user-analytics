"""Task 1 – User Overview analysis (handsets, per-user aggregation and EDA)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import config as C

APP_TOTAL_COLS = [f"{a} Total (Bytes)" for a in C.APP_NAMES]


# --------------------------------------------------------------------------- #
# Handsets
# --------------------------------------------------------------------------- #
def top_handsets(df: pd.DataFrame, n: int = 10, exclude_undefined: bool = False) -> pd.DataFrame:
    """Top ``n`` handset types by number of xDR sessions."""
    s = df[C.HANDSET_TYPE]
    if exclude_undefined:
        s = s[s.str.lower() != C.UNDEFINED_LABEL]
    counts = s.value_counts().head(n)
    return pd.DataFrame({"handset": counts.index, "sessions": counts.values,
                         "share_pct": (counts.values / len(df) * 100).round(2)})


def top_manufacturers(df: pd.DataFrame, n: int = 3, exclude_undefined: bool = True) -> pd.DataFrame:
    """Top ``n`` handset manufacturers by number of xDR sessions."""
    s = df[C.HANDSET_MANUFACTURER]
    if exclude_undefined:
        s = s[s.str.lower() != C.UNDEFINED_LABEL]
    counts = s.value_counts().head(n)
    return pd.DataFrame({"manufacturer": counts.index, "sessions": counts.values,
                         "share_pct": (counts.values / len(df) * 100).round(2)})


def top_handsets_per_manufacturer(df: pd.DataFrame, n_manufacturers: int = 3,
                                  n_handsets: int = 5) -> pd.DataFrame:
    """Top ``n_handsets`` handsets for each of the top ``n_manufacturers``."""
    makers = top_manufacturers(df, n_manufacturers)["manufacturer"]
    frames = []
    for maker in makers:
        counts = df.loc[df[C.HANDSET_MANUFACTURER] == maker, C.HANDSET_TYPE].value_counts().head(n_handsets)
        frames.append(pd.DataFrame({"manufacturer": maker, "handset": counts.index,
                                    "sessions": counts.values, "rank": range(1, len(counts) + 1)}))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Task 1.1 – per-user aggregation
# --------------------------------------------------------------------------- #
def aggregate_user_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Per MSISDN: number of sessions, total duration, total DL/UL and
    total volume per application.  Expects :func:`cleaning.add_total_columns`."""
    agg = {
        "xdr_sessions": (C.BEARER_ID, "count"),
        "total_duration_ms": (C.DURATION_MS, "sum"),
        "total_dl_bytes": (C.TOTAL_DL, "sum"),
        "total_ul_bytes": (C.TOTAL_UL, "sum"),
    }
    for app in C.APP_NAMES:
        agg[f"{app} Total (Bytes)"] = (f"{app} Total (Bytes)", "sum")
    # count() ignores NaN bearer ids – use size of group via MSISDN instead
    out = df.groupby(C.MSISDN).agg(**agg)
    out["xdr_sessions"] = df.groupby(C.MSISDN).size()
    out["total_data_bytes"] = out["total_dl_bytes"] + out["total_ul_bytes"]
    return out.reset_index()


# --------------------------------------------------------------------------- #
# Task 1.2 – EDA
# --------------------------------------------------------------------------- #
def describe_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Variable name, data type, number of unique values and an example."""
    return pd.DataFrame({
        "variable": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "n_unique": [df[c].nunique() for c in df.columns],
        "example": [df[c].dropna().iloc[0] if df[c].notna().any() else None for c in df.columns],
    })


def basic_metrics(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Mean, median, mode, min and max for quantitative variables."""
    cols = cols or list(df.select_dtypes("number").columns)
    rows = []
    for c in cols:
        s = df[c]
        rows.append({"variable": c, "mean": s.mean(), "median": s.median(),
                     "mode": s.mode().iloc[0] if not s.mode().empty else np.nan,
                     "min": s.min(), "max": s.max()})
    return pd.DataFrame(rows)


def dispersion(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Non-graphical univariate analysis: dispersion parameters per variable."""
    cols = cols or list(df.select_dtypes("number").columns)
    rows = []
    for c in cols:
        s = df[c].astype(float)
        q1, q3 = s.quantile([0.25, 0.75])
        mean = s.mean()
        rows.append({
            "variable": c, "range": s.max() - s.min(), "variance": s.var(), "std": s.std(),
            "iqr": q3 - q1, "q1": q1, "q3": q3,
            "cv": s.std() / mean if mean else np.nan,
            "skewness": s.skew(), "kurtosis": s.kurt(),
        })
    return pd.DataFrame(rows)


def app_vs_total_correlation(user_df: pd.DataFrame) -> pd.DataFrame:
    """Bivariate analysis: Pearson & Spearman correlation of each application
    with the total (DL+UL) data per user."""
    rows = []
    app_sum = user_df[APP_TOTAL_COLS].to_numpy().sum()
    for app in C.APP_NAMES:
        col = f"{app} Total (Bytes)"
        rows.append({
            "application": app,
            "pearson_r": user_df[col].corr(user_df["total_data_bytes"]),
            "spearman_rho": user_df[col].corr(user_df["total_data_bytes"], method="spearman"),
            # share of the summed per-app volume (in the real extract the per-app
            # columns do not add up to Total DL/UL, so that is not used as base)
            "share_of_app_volume_pct": user_df[col].sum() / app_sum * 100,
        })
    return pd.DataFrame(rows).sort_values("pearson_r", ascending=False).reset_index(drop=True)


def decile_segmentation(user_df: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """Segment users into decile classes of total session duration and report
    the total DL+UL data for the ``top`` highest decile classes."""
    ranks = user_df["total_duration_ms"].rank(method="first")
    deciles = pd.qcut(ranks, 10, labels=range(1, 11)).astype(int)
    seg = (user_df.assign(decile=deciles)
           .groupby("decile")
           .agg(users=(C.MSISDN, "count"),
                total_duration_ms=("total_duration_ms", "sum"),
                total_data_bytes=("total_data_bytes", "sum"),
                avg_data_per_user_bytes=("total_data_bytes", "mean"))
           .sort_index(ascending=False))
    seg = seg.head(top).reset_index()
    seg["decile"] = seg["decile"].map(lambda d: f"D{d}")
    return seg


def app_correlation_matrix(user_df: pd.DataFrame) -> pd.DataFrame:
    """Correlation matrix between the seven application data volumes."""
    m = user_df[APP_TOTAL_COLS].corr()
    m.index = m.columns = C.APP_NAMES
    return m


def pca_analysis(user_df: pd.DataFrame, n_components: int | None = None) -> dict:
    """Standardise the application volumes and run PCA.

    Returns explained variance per component and component loadings.
    """
    X = StandardScaler().fit_transform(user_df[APP_TOTAL_COLS])
    pca = PCA(n_components=n_components, random_state=C.RANDOM_STATE).fit(X)
    names = [f"PC{i + 1}" for i in range(pca.n_components_)]
    variance = pd.DataFrame({
        "component": names,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative": np.cumsum(pca.explained_variance_ratio_),
    })
    loadings = pd.DataFrame(pca.components_.T, index=C.APP_NAMES, columns=names)
    return {"variance": variance, "loadings": loadings,
            "components": pd.DataFrame(pca.transform(X)[:, :2], columns=["PC1", "PC2"])}


def pca_interpretation(pca_result: dict) -> list[str]:
    """Up to four plain-English bullet points describing the PCA result."""
    var = pca_result["variance"]
    load = pca_result["loadings"]
    n80 = int((var["cumulative"] < 0.80).sum() + 1)
    pc1_top = load["PC1"].abs().sort_values(ascending=False).index[:3].tolist()
    pc2_top = load["PC2"].abs().sort_values(ascending=False).index[:2].tolist()
    evr = var["explained_variance_ratio"]
    same_sign = bool((np.sign(load["PC1"]) == np.sign(load["PC1"].iloc[0])).all())
    pc1_meaning = ("an overall 'how much data does this user consume' axis (all apps load "
                   "with the same sign)" if same_sign else "a contrast between groups of apps")
    if n80 <= 3:
        compress = (f"Only {n80} component{'s keep' if n80 > 1 else ' keeps'} 80% of the variance, so the 7 app volumes can "
                    "be compressed to a few PCs for modelling with little information loss.")
    else:
        compress = (f"{n80} of 7 components are needed to keep 80% of the variance: app usage "
                    "is largely independent, so each app carries its own signal and the "
                    "original features should be kept for clustering.")
    return [
        f"PC1 explains {evr.iloc[0]:.1%} and PC2 {evr.iloc[1]:.1%} of the variance "
        f"({var['cumulative'].iloc[1]:.1%} together).",
        compress,
        f"PC1 is {pc1_meaning}, driven mostly by {', '.join(pc1_top)}.",
        f"PC2 mainly separates {pc2_top[0]} from {pc2_top[1]} usage – a 'type of usage' "
        "axis useful for tailoring bundles.",
    ]


def volume_consistency(df: pd.DataFrame) -> dict:
    """Data-quality check: summed per-app volume vs the Total DL/UL columns."""
    app_sum = sum(df[dl].sum() + df[ul].sum() for dl, ul in C.APPLICATIONS.values())
    total = df[C.TOTAL_DL].sum() + df[C.TOTAL_UL].sum()
    return {"app_volume_bytes": float(app_sum), "total_volume_bytes": float(total),
            "ratio_app_to_total": float(app_sum / total) if total else float("nan")}


def handset_recommendation(top_mf: pd.DataFrame, top_h: pd.DataFrame) -> str:
    """Short interpretation / recommendation for the marketing team."""
    makers = top_mf["manufacturer"].tolist()
    share = top_mf["share_pct"].sum()
    leader = top_h.loc[top_h["handset"].str.lower() != C.UNDEFINED_LABEL, "handset"].iloc[0]
    router = ""
    if re.match(C.ROUTER_PATTERN, leader):
        router = (f" The {leader} is a 4G home router, so TellCo should also market a fixed-wireless "
                  "home-broadband plan around it.")
    return (f"{', '.join(makers)} account for {share:.1f}% of all sessions. "
            f"The single most used device is the {leader}. Marketing should prioritise "
            f"device-bundled data plans and co-promotions with {makers[0]} and {makers[1]}, "
            "and target owners of older handsets with upgrade offers, since newer devices "
            "unlock higher-throughput (and higher-revenue) data use." + router)
