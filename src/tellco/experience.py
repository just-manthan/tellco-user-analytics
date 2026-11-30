"""Task 3 – Experience analytics (network parameters & handset)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from . import config as C

EXPERIENCE_METRICS = ["avg_tcp_retrans_bytes", "avg_rtt_ms", "avg_throughput_kbps"]


def _mode(s: pd.Series):
    m = s.mode(dropna=True)
    return m.iloc[0] if not m.empty else C.UNDEFINED_LABEL


def aggregate_experience(df: pd.DataFrame) -> pd.DataFrame:
    """Per customer: average TCP retransmission, RTT, throughput and handset.

    Missing values are expected to be treated beforehand
    (:func:`tellco.cleaning.clean_xdr`) but any remaining gaps are filled with
    the column mean (numeric) or mode (handset) here as well.
    """
    work = df[[C.MSISDN, C.HANDSET_TYPE, C.TCP_DL, C.TCP_UL, C.RTT_DL, C.RTT_UL, C.TP_DL, C.TP_UL]].copy()
    for col in [C.TCP_DL, C.TCP_UL, C.RTT_DL, C.RTT_UL, C.TP_DL, C.TP_UL]:
        work[col] = work[col].fillna(work[col].mean())
    work[C.HANDSET_TYPE] = work[C.HANDSET_TYPE].fillna(_mode(work[C.HANDSET_TYPE]))

    # session-level combined metrics (DL + UL)
    work["tcp"] = work[C.TCP_DL] + work[C.TCP_UL]
    work["rtt"] = work[C.RTT_DL] + work[C.RTT_UL]
    work["tp"] = work[C.TP_DL] + work[C.TP_UL]

    g = work.groupby(C.MSISDN)
    out = pd.DataFrame({
        "avg_tcp_retrans_bytes": g["tcp"].mean(),
        "avg_rtt_ms": g["rtt"].mean(),
        "avg_throughput_kbps": g["tp"].mean(),
        "handset_type": g[C.HANDSET_TYPE].agg(_mode),
    })
    return out.reset_index()


def top_bottom_frequent(df: pd.DataFrame, col: str, n: int = 10) -> pd.DataFrame:
    """Top ``n``, bottom ``n`` and ``n`` most frequent values of ``col``."""
    s = df[col].dropna()
    top = s.nlargest(n).reset_index(drop=True)
    bottom = s.nsmallest(n).reset_index(drop=True)
    freq = s.round(2).value_counts().head(n)
    return pd.DataFrame({
        "rank": range(1, n + 1),
        "top": top.reindex(range(n)).values,
        "bottom": bottom.reindex(range(n)).values,
        "most_frequent": pd.Series(freq.index).reindex(range(n)).values,
        "frequency": pd.Series(freq.values).reindex(range(n)).values,
    })


def session_level_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Session-level TCP, RTT and throughput (DL+UL) for Task 3.2."""
    return pd.DataFrame({
        "tcp_retrans_bytes": df[C.TCP_DL] + df[C.TCP_UL],
        "rtt_ms": df[C.RTT_DL] + df[C.RTT_UL],
        "throughput_kbps": df[C.TP_DL] + df[C.TP_UL],
    })


def per_handset(user_df: pd.DataFrame, metric: str, min_users: int = 30,
                top: int | None = 15) -> pd.DataFrame:
    """Distribution summary of ``metric`` per handset type.

    Handsets with fewer than ``min_users`` customers are dropped so that the
    averages are not driven by one or two devices.
    """
    g = user_df.groupby("handset_type")[metric]
    out = g.agg(users="count", mean="mean", median="median", std="std",
                p25=lambda s: s.quantile(0.25), p75=lambda s: s.quantile(0.75))
    out = out[out["users"] >= min_users].sort_values("users", ascending=False)
    if top:
        out = out.head(top)
    return out.sort_values("mean", ascending=False).reset_index()


def cluster_experience(user_df: pd.DataFrame, k: int = 3,
                       random_state: int = C.RANDOM_STATE) -> dict:
    """Standardise the experience metrics and run k-means.

    Clusters are relabelled by an *experience quality index*
    (``-z(tcp) - z(rtt) + z(throughput)``) so that 0 is always the worst
    experience and ``k-1`` the best.
    """
    sc = StandardScaler()
    X = sc.fit_transform(user_df[EXPERIENCE_METRICS])
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
    quality = -km.cluster_centers_[:, 0] - km.cluster_centers_[:, 1] + km.cluster_centers_[:, 2]
    order = np.argsort(quality)
    remap = {old: new for new, old in enumerate(order)}
    out = user_df.copy()
    out["experience_cluster"] = np.vectorize(remap.get)(km.labels_)
    names = {0: "Poor experience", k - 1: "Good experience"}
    out["experience_level"] = out["experience_cluster"].map(lambda c: names.get(c, "Average experience"))
    return {"users": out, "scaler": sc, "centers": km.cluster_centers_[order], "X": X}


def describe_experience_clusters(user_df: pd.DataFrame) -> pd.DataFrame:
    """Mean metrics per experience cluster plus a short text description."""
    stats = user_df.groupby(["experience_cluster", "experience_level"])[EXPERIENCE_METRICS].mean()
    stats.insert(0, "users", user_df.groupby(["experience_cluster", "experience_level"]).size())
    stats = stats.reset_index()
    overall = user_df[EXPERIENCE_METRICS].mean()

    def _describe(row) -> str:
        parts = []
        for m, label in [("avg_throughput_kbps", "throughput"), ("avg_rtt_ms", "latency (RTT)"),
                         ("avg_tcp_retrans_bytes", "TCP retransmission")]:
            ratio = row[m] / overall[m] if overall[m] else 1
            level = "high" if ratio > 1.2 else "low" if ratio < 0.8 else "average"
            parts.append(f"{level} {label}")
        return ", ".join(parts).capitalize()

    stats["description"] = stats.apply(_describe, axis=1)
    return stats
