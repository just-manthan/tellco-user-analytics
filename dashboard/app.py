"""TellCo User Analytics dashboard (Streamlit).

Run locally:   streamlit run dashboard/app.py
The dashboard reads the outputs written by ``tellco run`` (``artifacts/``).
If they are missing it builds a demo from synthetic data on first start.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from tellco import config as C

ART = Path(os.environ.get("TELLCO_ARTIFACTS", C.DEFAULT_ARTIFACT_DIR))
FS_PATH = Path(os.environ.get("TELLCO_FEATURE_STORE", C.DEFAULT_FEATURE_STORE))
PALETTE = ["#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#06b6d4", "#64748b"]
LEVEL_COLORS = {"Low engagement": "#94a3b8", "Medium engagement": "#60a5fa", "High engagement": "#1d4ed8",
                "Poor experience": "#ef4444", "Average experience": "#f59e0b", "Good experience": "#10b981"}

st.set_page_config(page_title="TellCo User Analytics", page_icon="📶", layout="wide")
px.defaults.color_discrete_sequence = PALETTE
px.defaults.template = "plotly_white"


# --------------------------------------------------------------------------- #
# Data access
# --------------------------------------------------------------------------- #
def ensure_artifacts() -> None:
    if (ART / "summary.json").exists():
        return
    with st.spinner("No analysis outputs found – building a demo from synthetic data (≈20 s)…"):
        from tellco.pipeline import run_pipeline
        run_pipeline(synthetic=True, artifact_dir=ART, feature_store_path=FS_PATH,
                     use_mlflow=False, n_synthetic=20_000)


@st.cache_data(show_spinner=False)
def read(rel: str, index_col=None) -> pd.DataFrame:
    path = ART / rel
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, index_col=index_col)


@st.cache_data(show_spinner=False)
def summary() -> dict:
    return json.loads((ART / "summary.json").read_text())


def gb(x: float) -> str:
    return f"{x / 1e9:,.2f} GB"


def kpi(cols, items):
    for col, (label, value, help_) in zip(cols, items, strict=False):
        col.metric(label, value, help=help_)


def note(text: str) -> None:
    st.markdown(f"<div style='background:#f1f5f9;border-left:4px solid #2563eb;padding:10px 14px;"
                f"border-radius:6px;margin:6px 0 14px'>{text}</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_home(s: dict) -> None:
    st.title("📶 TellCo – User Analytics")
    st.caption(f"Data source: **{s['data_source']}** · generated {s['generated_at']}")
    if s.get("is_synthetic"):
        st.warning("These numbers come from **synthetic demo data**. Run `tellco run --data "
                   "data/raw/telcom_data.xlsx` to analyse the real extract.")
    c = st.columns(4)
    kpi(c, [("Customers (MSISDN)", f"{s['n_users']:,}", "Unique customer numbers"),
            ("xDR sessions", f"{s['n_sessions_clean']:,}", "Sessions after cleaning"),
            ("Total data", f"{s['total_data_tb']:,.1f} TB", "DL + UL over the month"),
            ("Sessions / user", f"{s['avg_sessions_per_user']:.2f}", "Average")])

    st.subheader("Key findings")
    sat = pd.DataFrame(s["satisfaction_cluster_summary"])
    best = pd.DataFrame(s["model_results"]).iloc[0]
    st.markdown(f"""
- **Devices:** {', '.join(s['top_manufacturers'])} dominate ({s['top3_manufacturer_share_pct']:.1f}% of sessions);
  top handset is **{s['top_handset']}**.
- **Usage:** the three heaviest applications by volume are **{', '.join(s['top3_apps'])}**.
- **Engagement:** k-means splits users into {', '.join(f"{k}: {v:,}" for k, v in s['engagement_cluster_sizes'].items())};
  the elbow method suggests **k = {s['engagement_optimal_k']}**.
- **Experience:** {', '.join(f"{k}: {v:,}" for k, v in s['experience_cluster_sizes'].items())}.
- **Satisfaction:** the more-satisfied cluster holds **{int(sat.iloc[-1]['users']):,}** users
  (avg score {sat.iloc[-1]['avg_satisfaction_score']:.1f} vs {sat.iloc[0]['avg_satisfaction_score']:.1f}).
- **Model:** best regressor is **{s['best_model']}** (test R² = {best['test_r2']:.3f}, RMSE = {best['test_rmse']:.3f}).
""")
    st.subheader("Recommendation for marketing")
    note(s["handset_recommendation"])


def page_overview() -> None:
    st.title("Task 1 · User overview")
    t1, t2, t3, t4 = st.tabs(["Handsets", "Per-user aggregates", "Univariate & bivariate", "Correlation & PCA"])

    with t1:
        c1, c2 = st.columns([3, 2])
        th = read("overview/top_handsets.csv")
        c1.plotly_chart(px.bar(th.iloc[::-1], x="sessions", y="handset", orientation="h",
                               title="Top 10 handsets", text="share_pct"), width="stretch")
        tm = read("overview/top_manufacturers.csv")
        c2.plotly_chart(px.pie(tm, names="manufacturer", values="sessions", hole=0.5,
                               title="Top 3 manufacturers"), width="stretch")
        hpm = read("overview/top_handsets_per_manufacturer.csv")
        st.plotly_chart(px.bar(hpm, x="sessions", y="handset", color="manufacturer", orientation="h",
                               title="Top 5 handsets per top-3 manufacturer", height=520)
                        .update_yaxes(categoryorder="total ascending"), width="stretch")
        note(summary()["handset_recommendation"])

    users = read("overview/user_overview.parquet")
    with t2:
        st.dataframe(users.head(500), width="stretch", height=360)
        c1, c2 = st.columns(2)
        c1.markdown("**Basic metrics**")
        c1.dataframe(read("overview/basic_metrics.csv").round(2), width="stretch")
        c2.markdown("**Dispersion (non-graphical univariate)**")
        c2.dataframe(read("overview/dispersion.csv")[["variable", "std", "iqr", "cv", "skewness"]].round(2),
                     width="stretch")
        with st.expander("Missing values & outliers in the raw data"):
            m1, m2 = st.columns(2)
            m1.dataframe(read("overview/missing_report.csv").head(20), width="stretch")
            m2.dataframe(read("overview/outlier_report.csv").head(20), width="stretch")

    with t3:
        var = st.selectbox("Variable", ["total_data_bytes", "total_duration_ms", "xdr_sessions",
                                        *[f"{a} Total (Bytes)" for a in C.APP_NAMES]])
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.histogram(users, x=var, nbins=60, title=f"Distribution of {var}"),
                        width="stretch")
        c2.plotly_chart(px.box(users, y=var, title=f"Box plot of {var}"), width="stretch")
        app = st.selectbox("Application vs total data", C.APP_NAMES)
        sample = users.sample(min(len(users), 5000), random_state=0)
        st.plotly_chart(px.scatter(sample, x=f"{app} Total (Bytes)", y="total_data_bytes", opacity=0.4,
                                   trendline=None, title=f"{app} vs total DL+UL (sample of 5k users)"),
                        width="stretch")
        c1, c2 = st.columns(2)
        c1.dataframe(read("overview/app_vs_total.csv").round(3), width="stretch")
        dec = read("overview/deciles.csv")
        c2.plotly_chart(px.bar(dec, x="decile", y="total_data_bytes",
                               title="Total data – top 5 duration deciles"), width="stretch")

    with t4:
        corr = read("overview/app_correlation.csv", index_col=0)
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  title="Application data correlation"), width="stretch")
        pv = read("overview/pca_variance.csv")
        fig = go.Figure([go.Bar(x=pv["component"], y=pv["explained_variance_ratio"], name="Explained"),
                         go.Scatter(x=pv["component"], y=pv["cumulative"], name="Cumulative", mode="lines+markers")])
        c2.plotly_chart(fig.update_layout(title="PCA explained variance", yaxis_tickformat=".0%"),
                        width="stretch")
        for b in summary()["pca_interpretation"]:
            st.markdown(f"- {b}")


def page_engagement() -> None:
    st.title("Task 2 · User engagement")
    eng = read("engagement/user_engagement.parquet")
    metric = st.radio("Top-10 customers by", ["sessions_frequency", "session_duration_ms",
                                               "session_total_traffic_bytes"], horizontal=True)
    c1, c2 = st.columns([2, 3])
    top = read(f"engagement/top10_{metric}.csv")
    top[C.MSISDN] = top[C.MSISDN].astype("int64").astype(str)
    c1.dataframe(top, width="stretch", hide_index=True)
    sample = eng.sample(min(len(eng), 8000), random_state=0)
    c2.plotly_chart(px.scatter(sample, x="session_duration_ms", y="session_total_traffic_bytes",
                               color="engagement_level", size="sessions_frequency", log_x=True, log_y=True,
                               color_discrete_map=LEVEL_COLORS, title="Engagement clusters (k = 3)"),
                    width="stretch")
    st.subheader("Cluster statistics (non-normalised)")
    st.dataframe(read("engagement/cluster_stats.csv").round(1), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    apps = read("engagement/app_totals.csv")
    c1.plotly_chart(px.bar(apps, x="application", y="traffic_bytes", title="Total traffic per application"),
                    width="stretch")
    c2.plotly_chart(px.pie(apps.head(3), names="application", values="traffic_bytes", hole=0.5,
                           title="Top 3 most used applications"), width="stretch")
    app = st.selectbox("Top 10 most engaged users for", C.APP_NAMES)
    t = read("engagement/top10_per_app.csv")
    t = t[t["application"] == app].copy()
    t[C.MSISDN] = t[C.MSISDN].astype("int64").astype(str)
    st.dataframe(t, width="stretch", hide_index=True)

    el = read("engagement/elbow.csv")
    k = summary()["engagement_optimal_k"]
    fig = px.line(el, x="k", y="inertia", markers=True, title=f"Elbow method – optimal k = {k}")
    fig.add_vline(x=k, line_dash="dash", line_color="#ef4444")
    st.plotly_chart(fig, width="stretch")
    note(f"The inertia curve bends at <b>k = {k}</b>: adding clusters beyond this gives diminishing "
         "returns. Most customers sit in the low-engagement group, while a small group of heavy users "
         "generates a disproportionate share of traffic – these are the users for whom network "
         "capacity should be prioritised.")


def page_experience() -> None:
    st.title("Task 3 · Experience analytics")
    exp = read("experience/user_experience.parquet")
    t1, t2, t3 = st.tabs(["Top / bottom / frequent", "Per handset", "Experience clusters"])
    with t1:
        for name, file in [("TCP retransmission (bytes)", "values_tcp_retrans_bytes"),
                           ("RTT (ms)", "values_rtt_ms"), ("Throughput (kbps)", "values_throughput_kbps")]:
            st.markdown(f"**{name}**")
            st.dataframe(read(f"experience/{file}.csv").round(2), width="stretch", hide_index=True)
    with t2:
        tp = read("experience/throughput_per_handset.csv")
        handsets = tp["handset_type"].tolist()
        sub = exp[exp["handset_type"].isin(handsets)]
        st.plotly_chart(px.box(sub, x="handset_type", y="avg_throughput_kbps", points=False, log_y=True,
                               title="Average throughput per handset (15 most common)", height=520)
                        .update_xaxes(categoryorder="array", categoryarray=handsets), width="stretch")
        tcp = read("experience/tcp_per_handset.csv")
        st.plotly_chart(px.bar(tcp, x="handset_type", y="mean", title="Average TCP retransmission per handset",
                               labels={"mean": "bytes"}), width="stretch")
        note("Throughput varies strongly with the device: newer, higher-end handsets reach much higher "
             "average throughput, while older or low-end devices show more TCP retransmission. Part of "
             "the poor experience is therefore device-driven rather than network-driven.")
    with t3:
        desc = read("experience/cluster_description.csv")
        st.dataframe(desc.round(1), width="stretch", hide_index=True)
        sample = exp.sample(min(len(exp), 8000), random_state=0)
        st.plotly_chart(px.scatter_3d(sample, x="avg_rtt_ms", y="avg_throughput_kbps", z="avg_tcp_retrans_bytes",
                                      color="experience_level", color_discrete_map=LEVEL_COLORS, opacity=0.6,
                                      log_x=True, log_y=True, log_z=True, height=600,
                                      title="Experience clusters (k = 3)"), width="stretch")


def page_satisfaction() -> None:
    st.title("Task 4 · Satisfaction analysis")
    sat = read("satisfaction/user_scores.parquet")
    c1, c2 = st.columns([2, 3])
    top = read("satisfaction/top10_satisfied.csv")
    top[C.MSISDN] = top[C.MSISDN].astype("int64").astype(str)
    c1.markdown("**Top 10 satisfied customers**")
    c1.dataframe(top.round(2), width="stretch", hide_index=True)
    sample = sat.sample(min(len(sat), 8000), random_state=0)
    sample["cluster"] = sample["satisfaction_cluster"].map({0: "Less satisfied", 1: "More satisfied"})
    c2.plotly_chart(px.scatter(sample, x="engagement_score", y="experience_score", color="cluster",
                               color_discrete_sequence=["#ef4444", "#10b981"], opacity=0.5,
                               title="k-means (k = 2) on engagement & experience scores"),
                    width="stretch")
    st.subheader("Average scores per cluster")
    st.dataframe(read("satisfaction/cluster_summary.csv").round(2), width="stretch", hide_index=True)
    st.plotly_chart(px.histogram(sat, x="satisfaction_score", nbins=80, title="Satisfaction score distribution"),
                    width="stretch")
    st.subheader("Regression model")
    c1, c2 = st.columns(2)
    c1.dataframe(read("satisfaction/model_comparison.csv").round(4), width="stretch", hide_index=True)
    fi = read("satisfaction/feature_importance.csv")
    c2.plotly_chart(px.bar(fi.iloc[::-1], x="importance", y="feature", orientation="h",
                           title="Feature importance (best model)"), width="stretch")
    st.download_button("⬇ Download final score table (CSV)",
                       (ART / "satisfaction" / "final_user_scores.csv").read_bytes(),
                       "final_user_scores.csv", "text/csv")


def page_tracking() -> None:
    st.title("Model tracking (Task 4.7)")
    path = ART / "tracking" / "model_runs.csv"
    if not path.exists():
        st.info("No tracked runs yet.")
        return
    runs = pd.read_csv(path)
    st.dataframe(runs[["run_id", "run_name", "code_version", "source", "start_time", "end_time",
                       "duration_s", "status"]], width="stretch", hide_index=True)
    options = (runs["run_id"] + " · " + runs["run_name"]).tolist()
    rid = st.selectbox("Run", options, index=len(options) - 1)  # latest run first
    row = runs[runs["run_id"] == rid.split(" · ")[0]].iloc[0]
    c1, c2 = st.columns(2)
    c1.markdown("**Parameters**")
    c1.json(json.loads(row["params"]), expanded=False)
    c2.markdown("**Metrics**")
    c2.json(json.loads(row["metrics"]))
    st.markdown("**Artifacts:** " + ", ".join(Path(a).name for a in json.loads(row["artifacts"])))
    losses = sorted((ART / "tracking").glob(f"loss_{row['run_name']}_{row['run_id']}.csv"))
    if losses:
        hist = pd.read_csv(losses[0])
        st.plotly_chart(px.line(hist, x="step", y="value", color="metric", title="Loss convergence"),
                        width="stretch")
    st.caption("Full MLflow UI: `mlflow ui --backend-store-uri sqlite:///artifacts/tracking/mlflow.db`")


def page_predict() -> None:
    st.title("Predict a customer's satisfaction")
    from tellco.satisfaction import FEATURES, load_model, predict
    model_path = ART / "models" / "satisfaction_model.joblib"
    bundle = load_model(model_path)
    ref = read("satisfaction/user_scores.parquet")
    st.caption(f"Model: **{bundle.get('name', 'model')}** · defaults are the median customer")
    cols = st.columns(3)
    values = {}
    for i, f in enumerate(FEATURES):
        med = float(ref[f].median())
        values[f] = cols[i % 3].number_input(f, value=med, min_value=0.0, format="%.2f")
    score = float(predict(bundle, pd.DataFrame([values]))[0])
    pct = float((ref["satisfaction_score"] < score).mean() * 100)
    st.metric("Predicted satisfaction score", f"{score:.2f}", help="0–100 scale")
    st.progress(min(max(pct / 100, 0.0), 1.0), text=f"More satisfied than {pct:.0f}% of customers")


def page_feature_store() -> None:
    st.title("Feature store")
    if not FS_PATH.exists():
        st.info("Feature store not found.")
        return
    from tellco.feature_store import FeatureStore
    with FeatureStore(FS_PATH) as fs:
        groups = fs.list_groups()
        st.dataframe(groups, width="stretch", hide_index=True)
        name = st.selectbox("Preview feature group", groups["name"].unique())
        st.dataframe(fs.load(name).head(200), width="stretch")
    st.code('from tellco.feature_store import FeatureStore\n'
            'fs = FeatureStore("feature_store/features.db")\n'
            f'df = fs.load("{name}")  # latest version', language="python")


PAGES = {"🏠 Executive summary": None, "📱 User overview": page_overview, "🔥 Engagement": page_engagement,
         "📡 Experience": page_experience, "😊 Satisfaction": page_satisfaction,
         "🧪 Model tracking": page_tracking, "🎯 Predict": page_predict, "🗄 Feature store": page_feature_store}


def main() -> None:
    ensure_artifacts()
    s = summary()
    with st.sidebar:
        st.markdown("## TellCo analytics")
        choice = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
        st.divider()
        st.caption("User Overview · Engagement · Experience · Satisfaction")
        st.caption(f"Source: {s['data_source']}")
    if PAGES[choice] is None:
        page_home(s)
    else:
        PAGES[choice]()


main()
