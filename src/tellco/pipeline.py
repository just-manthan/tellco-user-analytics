"""End-to-end pipeline: load → clean → Tasks 1-4 → artifacts, feature store,
tracked model and exported scores.  Run it with ``tellco run``."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import cleaning, engagement, experience, overview, satisfaction
from . import config as C
from .data import generate_synthetic_xdr, load_raw
from .feature_store import FeatureStore
from .tracking import ExperimentTracker

log = logging.getLogger("tellco")


def _save(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=index)
    else:
        df.to_csv(path, index=index)


def run_pipeline(data_path: str | Path | None = None, synthetic: bool = False,
                 artifact_dir: str | Path = C.DEFAULT_ARTIFACT_DIR,
                 feature_store_path: str | Path = C.DEFAULT_FEATURE_STORE,
                 db_url: str | None = None, use_mlflow: bool = True,
                 n_synthetic: int = 20_000, elbow_max_k: int = 10,
                 cache_dir: str | Path | None = C.PROJECT_ROOT / "data" / "processed") -> dict:
    """Run all four analysis tasks and persist every output.

    Returns a summary dict (also written to ``<artifact_dir>/summary.json``).
    """
    t0 = time.time()
    out = Path(artifact_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ load
    if synthetic or data_path is None:
        log.info("Using synthetic data (%s sessions)", n_synthetic)
        raw = generate_synthetic_xdr(n_sessions=n_synthetic, n_users=max(200, n_synthetic // 3))
        source = "synthetic"
    else:
        log.info("Loading %s", data_path)
        raw = load_raw(data_path, cache_dir=cache_dir)
        source = Path(data_path).name
    _save(cleaning.missing_report(raw), out / "overview" / "missing_report.csv")
    _save(cleaning.outlier_report(raw), out / "overview" / "outlier_report.csv")
    _save(overview.describe_variables(raw), out / "overview" / "variables.csv")

    df = cleaning.clean_xdr(raw)
    log.info("Clean data: %s rows × %s cols", *df.shape)

    # ------------------------------------------------------------- Task 1
    top_h = overview.top_handsets(df, 10)
    top_mf = overview.top_manufacturers(df, 3)
    top_hpm = overview.top_handsets_per_manufacturer(df, 3, 5)
    _save(top_h, out / "overview" / "top_handsets.csv")
    _save(top_mf, out / "overview" / "top_manufacturers.csv")
    _save(top_hpm, out / "overview" / "top_handsets_per_manufacturer.csv")

    users = overview.aggregate_user_overview(df)
    _save(users, out / "overview" / "user_overview.parquet")
    quant = ["xdr_sessions", "total_duration_ms", "total_dl_bytes", "total_ul_bytes",
             "total_data_bytes", *overview.APP_TOTAL_COLS]
    _save(overview.basic_metrics(users, quant), out / "overview" / "basic_metrics.csv")
    _save(overview.dispersion(users, quant), out / "overview" / "dispersion.csv")
    _save(overview.app_vs_total_correlation(users), out / "overview" / "app_vs_total.csv")
    _save(overview.decile_segmentation(users), out / "overview" / "deciles.csv")
    _save(overview.app_correlation_matrix(users), out / "overview" / "app_correlation.csv", index=True)
    pca = overview.pca_analysis(users)
    _save(pca["variance"], out / "overview" / "pca_variance.csv")
    _save(pca["loadings"], out / "overview" / "pca_loadings.csv", index=True)
    pca_bullets = overview.pca_interpretation(pca)

    # ------------------------------------------------------------- Task 2
    eng_users = engagement.aggregate_engagement(df)
    for metric, top in engagement.top_n_per_metric(eng_users).items():
        _save(top, out / "engagement" / f"top10_{metric}.csv")
    eng = engagement.cluster_engagement(eng_users, k=3)
    _save(eng["users"], out / "engagement" / "user_engagement.parquet")
    eng_stats = engagement.cluster_stats(eng["users"], "engagement_cluster")
    _save(eng_stats, out / "engagement" / "cluster_stats.csv")
    app_users = engagement.app_traffic_per_user(df)
    _save(engagement.top_users_per_app(app_users), out / "engagement" / "top10_per_app.csv")
    app_tot = engagement.app_totals(app_users)
    _save(app_tot, out / "engagement" / "app_totals.csv")
    elbow_df = engagement.elbow(eng["X"], range(1, elbow_max_k + 1))
    best_k = engagement.optimal_k(elbow_df)
    _save(elbow_df, out / "engagement" / "elbow.csv")
    eng_k = engagement.cluster_engagement(eng_users, k=best_k)
    _save(engagement.cluster_stats(eng_k["users"], "engagement_cluster"),
          out / "engagement" / "cluster_stats_optimal_k.csv")

    # ------------------------------------------------------------- Task 3
    exp_users = experience.aggregate_experience(df)
    sess = experience.session_level_metrics(df)
    for col in sess.columns:
        _save(experience.top_bottom_frequent(sess, col), out / "experience" / f"values_{col}.csv")
    exp = experience.cluster_experience(exp_users, k=3)
    _save(exp["users"], out / "experience" / "user_experience.parquet")
    _save(experience.per_handset(exp["users"], "avg_throughput_kbps"),
          out / "experience" / "throughput_per_handset.csv")
    _save(experience.per_handset(exp["users"], "avg_tcp_retrans_bytes"),
          out / "experience" / "tcp_per_handset.csv")
    exp_desc = experience.describe_experience_clusters(exp["users"])
    _save(exp_desc, out / "experience" / "cluster_description.csv")

    # ------------------------------------------------------------- Task 4
    sat = satisfaction.satisfaction_table(satisfaction.engagement_scores(eng),
                                          satisfaction.experience_scores(exp))
    sat = satisfaction.cluster_scores(sat, k=2)
    _save(sat, out / "satisfaction" / "user_scores.parquet")
    _save(satisfaction.top_satisfied(sat), out / "satisfaction" / "top10_satisfied.csv")
    clus_sum = satisfaction.cluster_summary(sat)
    _save(clus_sum, out / "satisfaction" / "cluster_summary.csv")

    tracker = ExperimentTracker(log_dir=out / "tracking", use_mlflow=use_mlflow)
    model_res = satisfaction.train_satisfaction_model(sat, tracker=tracker, model_dir=out / "models")
    _save(model_res["results"], out / "satisfaction" / "model_comparison.csv")
    _save(model_res["feature_importance"], out / "satisfaction" / "feature_importance.csv")

    exported = satisfaction.export_scores(
        sat, csv_path=out / "satisfaction" / "final_user_scores.csv",
        db_url=db_url or str(out / "satisfaction" / "tellco.db"))

    # ------------------------------------------------------ feature store
    with FeatureStore(feature_store_path) as fs:
        tags = {"source": source}
        fs.save("user_overview", users, C.MSISDN, "Task 1.1 per-user session/app aggregates", tags)
        fs.save("user_engagement", eng["users"], C.MSISDN, "Task 2 engagement metrics + cluster", tags)
        fs.save("user_experience", exp["users"], C.MSISDN, "Task 3 experience metrics + cluster", tags)
        fs.save("user_satisfaction", sat.drop(columns=["handset_type"]), C.MSISDN,
                "Task 4 engagement/experience/satisfaction scores", tags)

    # ------------------------------------------------------------ summary
    total_bytes = float(users["total_data_bytes"].sum())
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": source,
        "is_synthetic": source == "synthetic",
        "n_sessions_raw": int(len(raw)),
        "n_sessions_clean": int(len(df)),
        "n_users": int(users[C.MSISDN].nunique()),
        "total_data_tb": total_bytes / 1e12,
        "avg_sessions_per_user": float(users["xdr_sessions"].mean()),
        "top_handset": top_h.iloc[0]["handset"],
        "top_manufacturers": top_mf["manufacturer"].tolist(),
        "top3_manufacturer_share_pct": float(top_mf["share_pct"].sum()),
        "handset_recommendation": overview.handset_recommendation(top_mf, top_h),
        "top3_apps": app_tot["application"].head(3).tolist(),
        "volume_consistency": overview.volume_consistency(df),
        "pca_interpretation": pca_bullets,
        "engagement_optimal_k": best_k,
        "engagement_cluster_sizes": eng["users"]["engagement_level"].value_counts().to_dict(),
        "experience_cluster_sizes": exp["users"]["experience_level"].value_counts().to_dict(),
        "satisfaction_cluster_summary": clus_sum.to_dict(orient="records"),
        "best_model": model_res["best_model"],
        "model_results": model_res["results"].to_dict(orient="records"),
        "exported": exported,
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("Pipeline finished in %.1fs", summary["runtime_s"])
    return summary
