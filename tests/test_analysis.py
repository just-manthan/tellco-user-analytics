import numpy as np
import pandas as pd
import pytest

from tellco import config as C
from tellco import engagement, experience, overview


# ------------------------------------------------------------------ Task 1
def test_top_handsets(clean_df):
    top = overview.top_handsets(clean_df, 10)
    assert len(top) == 10 and top["sessions"].is_monotonic_decreasing
    no_undef = overview.top_handsets(clean_df, 10, exclude_undefined=True)
    assert C.UNDEFINED_LABEL not in no_undef["handset"].str.lower().tolist()


def test_top_manufacturers_and_handsets(clean_df):
    mf = overview.top_manufacturers(clean_df, 3)
    assert mf["manufacturer"].tolist() == ["Apple", "Samsung", "Huawei"]
    hpm = overview.top_handsets_per_manufacturer(clean_df, 3, 5)
    assert hpm.groupby("manufacturer").size().le(5).all()
    for _, row in hpm.iterrows():
        assert row["handset"].startswith(row["manufacturer"])
    text = overview.handset_recommendation(mf, overview.top_handsets(clean_df))
    assert "Apple" in text


def test_aggregate_user_overview(clean_df):
    users = overview.aggregate_user_overview(clean_df)
    assert users[C.MSISDN].is_unique
    assert users["xdr_sessions"].sum() == len(clean_df)
    assert np.isclose(users["total_data_bytes"].sum(), clean_df[[C.TOTAL_DL, C.TOTAL_UL]].sum().sum())


def test_eda_functions(clean_df):
    users = overview.aggregate_user_overview(clean_df)
    assert len(overview.describe_variables(clean_df)) == clean_df.shape[1]
    bm = overview.basic_metrics(users, ["total_data_bytes"])
    assert {"mean", "median", "mode"} <= set(bm.columns)
    disp = overview.dispersion(users)
    assert (disp["std"] >= 0).all() and "skewness" in disp
    corr = overview.app_vs_total_correlation(users)
    assert len(corr) == 7 and corr["pearson_r"].between(-1, 1).all()
    dec = overview.decile_segmentation(users)
    assert dec["decile"].tolist() == ["D10", "D9", "D8", "D7", "D6"]
    m = overview.app_correlation_matrix(users)
    assert m.shape == (7, 7) and np.allclose(np.diag(m), 1)


def test_volume_consistency(clean_df):
    vc = overview.volume_consistency(clean_df)
    assert vc["app_volume_bytes"] > 0 and 0.5 < vc["ratio_app_to_total"] < 1.5


def test_pca(clean_df):
    users = overview.aggregate_user_overview(clean_df)
    res = overview.pca_analysis(users)
    assert np.isclose(res["variance"]["cumulative"].iloc[-1], 1.0)
    assert res["loadings"].shape == (7, 7)
    bullets = overview.pca_interpretation(res)
    assert 1 <= len(bullets) <= 4


def test_pca_interpretation_branches():
    var = pd.DataFrame({"component": ["PC1", "PC2", "PC3"],
                        "explained_variance_ratio": [0.3, 0.3, 0.4], "cumulative": [0.3, 0.6, 1.0]})
    load = pd.DataFrame({"PC1": [0.5, -0.5, 0.1], "PC2": [0.1, 0.9, -0.2]}, index=["A", "B", "C"])
    out = overview.pca_interpretation({"variance": var, "loadings": load})
    assert "contrast" in out[2]


# ------------------------------------------------------------------ Task 2
def test_engagement_aggregation(clean_df):
    eng = engagement.aggregate_engagement(clean_df)
    assert set(engagement.ENGAGEMENT_METRICS) <= set(eng.columns)
    tops = engagement.top_n_per_metric(eng)
    assert all(len(t) == 10 for t in tops.values())


def test_cluster_engagement_ordered(eng_result):
    users = eng_result["users"]
    means = users.groupby("engagement_cluster")["session_total_traffic_bytes"].mean()
    assert means.is_monotonic_increasing
    assert set(users["engagement_level"]) <= set(engagement.ENGAGEMENT_LABELS.values())
    stats = engagement.cluster_stats(users, "engagement_cluster")
    assert stats["users"].sum() == len(users)
    assert {"sessions_frequency_min", "sessions_frequency_max", "sessions_frequency_mean",
            "sessions_frequency_sum"} <= set(stats.columns)


def test_scalers():
    assert engagement.get_scaler("standard").__class__.__name__ == "StandardScaler"
    with pytest.raises(ValueError):
        engagement.get_scaler("robust")


def test_app_engagement(clean_df):
    apps = engagement.app_traffic_per_user(clean_df)
    top = engagement.top_users_per_app(apps)
    assert len(top) == 70
    tot = engagement.app_totals(apps)
    assert np.isclose(tot["share_pct"].sum(), 100, atol=0.1)


def test_elbow_and_optimal_k(eng_result):
    el = engagement.elbow(eng_result["X"], range(1, 7))
    assert el["inertia"].is_monotonic_decreasing
    k = engagement.optimal_k(el)
    assert 2 <= k <= 5


def test_optimal_k_synthetic_curve():
    el = pd.DataFrame({"k": [1, 2, 3, 4, 5, 6], "inertia": [100, 40, 15, 12, 10, 9]})
    assert engagement.optimal_k(el) == 3
    assert engagement.optimal_k(el.head(2)) == 2


# ------------------------------------------------------------------ Task 3
def test_aggregate_experience(clean_df):
    exp = experience.aggregate_experience(clean_df)
    assert exp[C.MSISDN].is_unique
    assert not exp[experience.EXPERIENCE_METRICS].isna().any().any()


def test_aggregate_experience_fills_gaps(clean_df):
    df = clean_df.copy()
    df.loc[df.index[:5], C.RTT_DL] = np.nan
    df.loc[df.index[:5], C.HANDSET_TYPE] = np.nan
    exp = experience.aggregate_experience(df)
    assert not exp.isna().any().any()


def test_top_bottom_frequent():
    df = pd.DataFrame({"v": [1, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]})
    t = experience.top_bottom_frequent(df, "v", 3)
    assert t["top"].tolist() == [11, 10, 9]
    assert t["bottom"].tolist() == [1, 1, 1]
    assert t["most_frequent"].iloc[0] == 1 and t["frequency"].iloc[0] == 3


def test_session_level_and_handset(clean_df, exp_result):
    sess = experience.session_level_metrics(clean_df)
    assert list(sess.columns) == ["tcp_retrans_bytes", "rtt_ms", "throughput_kbps"]
    ph = experience.per_handset(exp_result["users"], "avg_throughput_kbps", min_users=5, top=5)
    assert len(ph) <= 5 and (ph["users"] >= 5).all()


def test_experience_clusters(exp_result):
    users = exp_result["users"]
    assert set(users["experience_cluster"]) == {0, 1, 2}
    desc = experience.describe_experience_clusters(users)
    assert len(desc) == 3 and desc["description"].str.len().gt(0).all()
    # worst cluster has the lowest quality index
    z = (users[experience.EXPERIENCE_METRICS] - users[experience.EXPERIENCE_METRICS].mean()) \
        / users[experience.EXPERIENCE_METRICS].std(ddof=0)
    q = (-z["avg_tcp_retrans_bytes"] - z["avg_rtt_ms"] + z["avg_throughput_kbps"]).groupby(
        users["experience_cluster"]).mean()
    assert q.idxmin() == 0 and q.idxmax() == 2
