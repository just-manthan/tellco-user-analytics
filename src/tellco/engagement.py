"""Task 2 – User Engagement analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from . import config as C

ENGAGEMENT_METRICS = ["sessions_frequency", "session_duration_ms", "session_total_traffic_bytes"]
ENGAGEMENT_LABELS = {0: "Low engagement", 1: "Medium engagement", 2: "High engagement"}


def aggregate_engagement(df: pd.DataFrame) -> pd.DataFrame:
    """Session frequency, total duration and total traffic per MSISDN."""
    g = df.groupby(C.MSISDN)
    out = pd.DataFrame({
        "sessions_frequency": g.size(),
        "session_duration_ms": g[C.DURATION_MS].sum(),
        "session_total_traffic_bytes": g[C.TOTAL_DL].sum() + g[C.TOTAL_UL].sum(),
    })
    return out.reset_index()


def top_n_per_metric(user_df: pd.DataFrame, metrics: list[str] = ENGAGEMENT_METRICS,
                     n: int = 10) -> dict[str, pd.DataFrame]:
    """Top ``n`` customers for each metric."""
    return {m: user_df.nlargest(n, m)[[C.MSISDN, m]].reset_index(drop=True) for m in metrics}


def get_scaler(kind: str = "minmax"):
    if kind == "minmax":
        return MinMaxScaler()
    if kind == "standard":
        return StandardScaler()
    raise ValueError("kind must be 'minmax' or 'standard'")


def _order_clusters(centers: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Relabel clusters so that 0 = lowest mean centroid … k-1 = highest.

    K-means labels are arbitrary; ordering them makes outputs reproducible and
    lets cluster 0 always mean "least engaged"."""
    order = np.argsort(centers.mean(axis=1))
    remap = {old: new for new, old in enumerate(order)}
    return centers[order], np.vectorize(remap.get)(labels)


def cluster_engagement(user_df: pd.DataFrame, k: int = 3, scaler: str = "minmax",
                       random_state: int = C.RANDOM_STATE) -> dict:
    """Normalise the engagement metrics and run k-means.

    Returns the user table with a ``engagement_cluster`` column, the fitted
    scaler and the (ordered) centroids in normalised space.
    """
    sc = get_scaler(scaler)
    X = sc.fit_transform(user_df[ENGAGEMENT_METRICS])
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
    centers, labels = _order_clusters(km.cluster_centers_, km.labels_)
    out = user_df.copy()
    out["engagement_cluster"] = labels
    if k == 3:
        out["engagement_level"] = out["engagement_cluster"].map(ENGAGEMENT_LABELS)
    return {"users": out, "scaler": sc, "centers": centers, "X": X, "inertia": km.inertia_}


def cluster_stats(user_df: pd.DataFrame, cluster_col: str,
                  metrics: list[str] = ENGAGEMENT_METRICS) -> pd.DataFrame:
    """Min, max, mean and total of the non-normalised metrics per cluster."""
    stats = user_df.groupby(cluster_col)[metrics].agg(["min", "max", "mean", "sum"])
    stats.columns = [f"{m}_{s}" for m, s in stats.columns]
    stats.insert(0, "users", user_df.groupby(cluster_col).size())
    return stats.reset_index()


def app_traffic_per_user(df: pd.DataFrame) -> pd.DataFrame:
    """Total traffic (DL+UL) per application per user."""
    cols = {app: f"{app} Total (Bytes)" for app in C.APP_NAMES}
    out = df.groupby(C.MSISDN)[list(cols.values())].sum()
    out.columns = list(cols)
    return out.reset_index()


def top_users_per_app(app_df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Top ``n`` most engaged users per application (long format)."""
    frames = []
    for app in C.APP_NAMES:
        top = app_df.nlargest(n, app)[[C.MSISDN, app]].rename(columns={app: "traffic_bytes"})
        top.insert(0, "application", app)
        top["rank"] = range(1, len(top) + 1)
        frames.append(top)
    return pd.concat(frames, ignore_index=True)


def app_totals(app_df: pd.DataFrame) -> pd.DataFrame:
    """Total traffic per application across all users, descending."""
    totals = app_df[C.APP_NAMES].sum().sort_values(ascending=False)
    return pd.DataFrame({"application": totals.index, "traffic_bytes": totals.values,
                         "share_pct": (totals.values / totals.sum() * 100).round(2)})


def elbow(X: np.ndarray, k_range: range = range(1, 11),
          random_state: int = C.RANDOM_STATE) -> pd.DataFrame:
    """Within-cluster sum of squares (inertia) for each k."""
    rows = [{"k": k, "inertia": KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X).inertia_}
            for k in k_range]
    return pd.DataFrame(rows)


def optimal_k(elbow_df: pd.DataFrame) -> int:
    """Knee of the elbow curve: the point farthest from the straight line
    joining the first and last points (the "kneedle" heuristic)."""
    x = elbow_df["k"].to_numpy(float)
    y = elbow_df["inertia"].to_numpy(float)
    if len(x) < 3:
        return int(x[-1])
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min() or 1)
    # distance from line from (0,1) to (1,0)
    dist = np.abs(xn + yn - 1) / np.sqrt(2)
    return int(x[np.argmax(dist)])
