"""Task 4 – Satisfaction analysis, regression model and export."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .engagement import ENGAGEMENT_METRICS
from .experience import EXPERIENCE_METRICS
from .tracking import ExperimentTracker

FEATURES = ENGAGEMENT_METRICS + EXPERIENCE_METRICS
TARGET = "satisfaction_score"


def distance_to_centroid(X: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    """Euclidean distance of every row of ``X`` to ``centroid``."""
    return np.linalg.norm(np.asarray(X) - np.asarray(centroid), axis=1)


def rescale_0_100(values: np.ndarray) -> np.ndarray:
    """Min-max rescale to 0-100 so both scores are on the same scale before
    averaging (engagement and experience live in differently-scaled spaces)."""
    values = np.asarray(values, dtype=float)
    rng = values.max() - values.min()
    return np.zeros_like(values) if rng == 0 else (values - values.min()) / rng * 100


def engagement_scores(eng: dict) -> pd.DataFrame:
    """Engagement score = distance to the *least engaged* cluster centroid
    (cluster 0 after ordering in :func:`engagement.cluster_engagement`)."""
    users = eng["users"][[C.MSISDN, *ENGAGEMENT_METRICS]].copy()
    users["engagement_distance"] = distance_to_centroid(eng["X"], eng["centers"][0])
    users["engagement_score"] = rescale_0_100(users["engagement_distance"])
    return users


def experience_scores(exp: dict) -> pd.DataFrame:
    """Experience score = distance to the *worst experience* cluster centroid."""
    users = exp["users"][[C.MSISDN, *EXPERIENCE_METRICS, "handset_type"]].copy()
    users["experience_distance"] = distance_to_centroid(exp["X"], exp["centers"][0])
    users["experience_score"] = rescale_0_100(users["experience_distance"])
    return users


def satisfaction_table(eng_scores: pd.DataFrame, exp_scores: pd.DataFrame) -> pd.DataFrame:
    """Merge both scores and compute satisfaction = mean(engagement, experience)."""
    df = eng_scores.merge(exp_scores, on=C.MSISDN, how="inner")
    df[TARGET] = df[["engagement_score", "experience_score"]].mean(axis=1)
    return df


def top_satisfied(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    cols = [C.MSISDN, "engagement_score", "experience_score", TARGET]
    return df.nlargest(n, TARGET)[cols].reset_index(drop=True)


def _evaluate(y_true, y_pred) -> dict:
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred))}


def candidate_models(random_state: int = C.RANDOM_STATE) -> dict:
    return {
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
        "random_forest": RandomForestRegressor(n_estimators=150, max_depth=12, n_jobs=-1,
                                               random_state=random_state),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                                       max_depth=4, subsample=0.8,
                                                       random_state=random_state),
    }


def train_satisfaction_model(df: pd.DataFrame, tracker: ExperimentTracker | None = None,
                             models: dict | None = None, test_size: float = 0.2,
                             model_dir: str | Path = "artifacts/models",
                             random_state: int = C.RANDOM_STATE) -> dict:
    """Train several regressors to predict the satisfaction score from the raw
    engagement + experience metrics, log every run and keep the best (lowest
    test RMSE) model on disk."""
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=random_state)
    models = models or candidate_models(random_state)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results = []
    best = None
    for name, model in models.items():
        ctx = tracker.start_run(name, source="tellco.satisfaction") if tracker else _NoRun()
        with ctx as run:
            params = {k: v for k, v in model.get_params().items()
                      if isinstance(v, (int, float, str, bool, type(None)))}
            params.update({"model": name, "features": ",".join(FEATURES), "test_size": test_size,
                           "n_train": len(X_tr), "n_test": len(X_te)})
            if run:
                run.log_params(params)
            model.fit(X_tr, y_tr)
            # loss convergence for boosted models
            if run and hasattr(model, "train_score_"):
                for step, loss in enumerate(model.train_score_, start=1):
                    run.log_metric("train_loss", loss, step=step)
                for step, pred in enumerate(model.staged_predict(X_te), start=1):
                    run.log_metric("test_mse", mean_squared_error(y_te, pred), step=step)
            train_m = _evaluate(y_tr, model.predict(X_tr))
            test_m = _evaluate(y_te, model.predict(X_te))
            path = model_dir / f"{name}.joblib"
            joblib.dump({"model": model, "features": FEATURES}, path)
            if run:
                run.log_metrics({f"train_{k}": v for k, v in train_m.items()})
                run.log_metrics({f"test_{k}": v for k, v in test_m.items()})
                run.log_artifact(path)
        row = {"model": name, **{f"train_{k}": v for k, v in train_m.items()},
               **{f"test_{k}": v for k, v in test_m.items()}}
        results.append(row)
        if best is None or test_m["rmse"] < best[1]:
            best = (name, test_m["rmse"], model)
    best_path = model_dir / "satisfaction_model.joblib"
    joblib.dump({"model": best[2], "features": FEATURES, "name": best[0]}, best_path)
    importance = _feature_importance(best[2])
    return {"results": pd.DataFrame(results).sort_values("test_rmse").reset_index(drop=True),
            "best_model": best[0], "model_path": best_path, "model": best[2],
            "feature_importance": importance}


def _feature_importance(model) -> pd.DataFrame:
    est = model[-1] if hasattr(model, "steps") else model
    if hasattr(est, "feature_importances_"):
        vals = est.feature_importances_
    elif hasattr(est, "coef_"):
        vals = np.abs(est.coef_)
    else:  # pragma: no cover
        vals = np.zeros(len(FEATURES))
    return (pd.DataFrame({"feature": FEATURES, "importance": vals})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def load_model(path: str | Path):
    return joblib.load(path)


def predict(model_bundle: dict, features: pd.DataFrame) -> np.ndarray:
    return model_bundle["model"].predict(features[model_bundle["features"]])


def cluster_scores(df: pd.DataFrame, k: int = 2, random_state: int = C.RANDOM_STATE) -> pd.DataFrame:
    """k-means (k=2) on the engagement & experience scores; cluster 1 = more satisfied."""
    X = df[["engagement_score", "experience_score"]].to_numpy()
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
    order = np.argsort(km.cluster_centers_.sum(axis=1))
    remap = {old: new for new, old in enumerate(order)}
    out = df.copy()
    out["satisfaction_cluster"] = np.vectorize(remap.get)(km.labels_)
    return out


def cluster_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Average satisfaction & experience (and engagement) score per cluster."""
    return (df.groupby("satisfaction_cluster")
              .agg(users=(C.MSISDN, "count"),
                   avg_satisfaction_score=(TARGET, "mean"),
                   avg_experience_score=("experience_score", "mean"),
                   avg_engagement_score=("engagement_score", "mean"))
              .reset_index())


def export_scores(df: pd.DataFrame, csv_path: str | Path | None = None,
                  db_url: str | None = None, table: str = "user_satisfaction") -> dict:
    """Export user id + engagement, experience & satisfaction scores.

    ``db_url`` may be a SQLite file path or any SQLAlchemy URL
    (e.g. ``mysql+pymysql://user:pwd@localhost:3306/tellco``).
    """
    cols = [C.MSISDN, "engagement_score", "experience_score", TARGET]
    if "satisfaction_cluster" in df.columns:
        cols.append("satisfaction_cluster")
    final = df[cols].rename(columns={C.MSISDN: "msisdn"})
    final["msisdn"] = final["msisdn"].astype("int64")
    out = {}
    if csv_path:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        final.to_csv(csv_path, index=False)
        out["csv"] = str(csv_path)
    if db_url:
        if "://" in db_url and not db_url.startswith("sqlite:///"):
            from sqlalchemy import create_engine  # optional dependency
            engine = create_engine(db_url)
            final.to_sql(table, engine, if_exists="replace", index=False)
        else:
            path = db_url.replace("sqlite:///", "")
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(path) as conn:
                final.to_sql(table, conn, if_exists="replace", index=False)
        out["db"] = db_url
    return out


class _NoRun:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
