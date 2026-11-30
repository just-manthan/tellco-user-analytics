"""Render static PNG charts from the pipeline artifacts (for slides / report).

Usage:  python scripts/make_figures.py [--artifacts artifacts] [--out reports/figures]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, AMBER, GREEN, RED, GREY, INK = "#2563eb", "#f59e0b", "#10b981", "#ef4444", "#94a3b8", "#0f172a"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 13,
    "axes.edgecolor": "#cbd5e1", "axes.labelcolor": INK, "xtick.color": "#475569", "ytick.color": "#475569",
})


def _short(name: str, n: int = 32) -> str:
    return name if len(name) <= n else name[: n - 1] + "…"


def _gb(x):
    return x / 1e9


def main(art: Path, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    def save(fig, name):
        p = out / f"{name}.png"
        fig.savefig(p, facecolor="white")
        plt.close(fig)
        saved.append(p)

    # 1. Top handsets
    th = pd.read_csv(art / "overview/top_handsets.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = [GREY if h.lower() == "undefined" else BLUE for h in th["handset"]]
    ax.barh([_short(h) for h in th["handset"]], th["sessions"], color=colors)
    for y, (v, s) in enumerate(zip(th["sessions"], th["share_pct"], strict=True)):
        ax.text(v, y, f"  {s:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_title("Top 10 handsets by xDR sessions")
    ax.set_xlabel("sessions")
    save(fig, "01_top_handsets")

    # 2. Top 5 handsets per top-3 manufacturer
    hpm = pd.read_csv(art / "overview/top_handsets_per_manufacturer.csv")
    makers = hpm["manufacturer"].unique()
    fig, axes = plt.subplots(1, len(makers), figsize=(13, 4.2))
    for ax, m, c in zip(np.atleast_1d(axes), makers, [BLUE, AMBER, GREEN], strict=False):
        d = hpm[hpm["manufacturer"] == m].iloc[::-1]
        ax.barh([_short(h.replace(m, "").strip(), 26) for h in d["handset"]], d["sessions"], color=c)
        ax.set_title(m)
    fig.suptitle("Top 5 handsets for each of the top 3 manufacturers", fontweight="bold")
    fig.tight_layout()
    save(fig, "02_handsets_per_manufacturer")

    # 3. App totals
    apps = pd.read_csv(art / "engagement/app_totals.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    cols = [BLUE if i < 3 else GREY for i in range(len(apps))]
    ax.bar(apps["application"], apps["traffic_bytes"] / 1e12, color=cols)
    for i, (v, s) in enumerate(zip(apps["traffic_bytes"] / 1e12, apps["share_pct"], strict=True)):
        ax.text(i, v, f"{s:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("TB (DL+UL)")
    ax.set_title("Total traffic per application (top 3 highlighted)")
    save(fig, "03_app_totals")

    # 4. Deciles
    dec = pd.read_csv(art / "overview/deciles.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(dec["decile"], dec["total_data_bytes"] / 1e12, color=BLUE)
    ax.set_ylabel("TB (DL+UL)")
    ax.set_title("Total data of the top-5 session-duration deciles")
    save(fig, "04_deciles")

    # 5. Correlation heatmap
    corr = pd.read_csv(art / "overview/app_correlation.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(corr.values[i, j]) > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation between application data volumes")
    save(fig, "05_app_correlation")

    # 6. PCA
    pv = pd.read_csv(art / "overview/pca_variance.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(pv["component"], pv["explained_variance_ratio"] * 100, color=BLUE, label="per component")
    ax.plot(pv["component"], pv["cumulative"] * 100, color=AMBER, marker="o", label="cumulative")
    ax.axhline(80, ls="--", color=GREY, lw=1)
    ax.set_ylabel("% variance explained")
    ax.set_title("PCA on the 7 application volumes")
    ax.legend(frameon=False)
    save(fig, "06_pca")

    # 7. Engagement clusters
    eng = pd.read_parquet(art / "engagement/user_engagement.parquet")
    sample = eng.sample(min(len(eng), 15000), random_state=0)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for lvl, c in [("Low engagement", GREY), ("Medium engagement", AMBER), ("High engagement", BLUE)]:
        d = sample[sample["engagement_level"] == lvl]
        ax.scatter(d["session_duration_ms"] / 6e4, _gb(d["session_total_traffic_bytes"]), s=8, alpha=0.5,
                   color=c, label=f"{lvl} ({(eng['engagement_level'] == lvl).sum():,})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("total session duration (minutes, log)")
    ax.set_ylabel("total traffic (GB, log)")
    ax.set_title("Engagement clusters (k-means, k = 3)")
    ax.legend(frameon=False, markerscale=2)
    save(fig, "07_engagement_clusters")

    # 8. Elbow
    el = pd.read_csv(art / "engagement/elbow.csv")
    k = json.loads((art / "summary.json").read_text())["engagement_optimal_k"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(el["k"], el["inertia"], marker="o", color=BLUE)
    ax.axvline(k, ls="--", color=RED)
    ax.text(k, el["inertia"].max(), f"  optimal k = {k}", color=RED, va="top")
    ax.set_xlabel("k")
    ax.set_ylabel("inertia (within-cluster SSE)")
    ax.set_title("Elbow method on normalised engagement metrics")
    save(fig, "08_elbow")

    # 9. Throughput per handset
    exp = pd.read_parquet(art / "experience/user_experience.parquet")
    tp = pd.read_csv(art / "experience/throughput_per_handset.csv").head(10)
    data = [exp.loc[exp["handset_type"] == h, "avg_throughput_kbps"].to_numpy() for h in tp["handset_type"]]
    fig, ax = plt.subplots(figsize=(9, 5))
    horiz = ({"orientation": "horizontal"} if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10)
             else {"vert": False})
    ax.boxplot(data, **horiz, showfliers=False, patch_artist=True,
               boxprops={"facecolor": "#dbeafe", "edgecolor": BLUE}, medianprops={"color": RED})
    ax.set_yticks(range(1, len(tp) + 1), [_short(h) for h in tp["handset_type"]])
    ax.set_xlabel("average throughput per user (kbps)")
    ax.set_title("Throughput distribution – 10 handsets with highest mean")
    save(fig, "09_throughput_handset")

    # 10. TCP per handset
    tcp = pd.read_csv(art / "experience/tcp_per_handset.csv").head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh([_short(h) for h in tcp["handset_type"]], tcp["mean"] / 1e6, color=RED)
    ax.set_xlabel("average TCP retransmission per user (MB)")
    ax.set_title("TCP retransmission – 10 worst handsets")
    save(fig, "10_tcp_handset")

    # 11. Experience clusters
    desc = pd.read_csv(art / "experience/cluster_description.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    colors = [RED, AMBER, GREEN]
    for ax, (m, lab) in zip(axes, [("avg_throughput_kbps", "throughput (kbps)"), ("avg_rtt_ms", "RTT (ms)"),
                                   ("avg_tcp_retrans_bytes", "TCP retrans (MB)")], strict=True):
        vals = desc[m] / (1e6 if "tcp" in m else 1)
        ax.bar(desc["experience_level"].str.replace(" experience", ""), vals, color=colors)
        ax.set_title(lab)
    fig.suptitle("Experience clusters (k-means, k = 3) – mean per cluster", fontweight="bold")
    fig.tight_layout()
    save(fig, "11_experience_clusters")

    # 12. Satisfaction scatter
    sat = pd.read_parquet(art / "satisfaction/user_scores.parquet")
    sample = sat.sample(min(len(sat), 15000), random_state=0)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for c, col, lab in [(0, RED, "Less satisfied"), (1, GREEN, "More satisfied")]:
        d = sample[sample["satisfaction_cluster"] == c]
        ax.scatter(d["engagement_score"], d["experience_score"], s=8, alpha=0.5, color=col,
                   label=f"{lab} ({(sat['satisfaction_cluster'] == c).sum():,})")
    ax.set_xlabel("engagement score (0–100)")
    ax.set_ylabel("experience score (0–100)")
    ax.set_title("Satisfaction clusters (k-means, k = 2)")
    ax.legend(frameon=False, markerscale=2)
    save(fig, "12_satisfaction_clusters")

    # 13. Model comparison + loss curve
    mc = pd.read_csv(art / "satisfaction/model_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(mc["model"].str.replace("_", "\n"), mc["test_r2"], color=BLUE)
    for i, v in enumerate(mc["test_r2"]):
        axes[0].text(i, v, f"{v:.3f}", ha="center", va="bottom")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Test R² by model")
    losses = sorted((art / "tracking").glob("loss_gradient_boosting_*.csv"))
    if losses:
        h = pd.read_csv(losses[-1])
        for metric, c in [("train_loss", BLUE), ("test_mse", AMBER)]:
            d = h[h["metric"] == metric]
            axes[1].plot(d["step"], d["value"], color=c, label=metric)
        axes[1].set_yscale("log")
        axes[1].legend(frameon=False)
    axes[1].set_xlabel("boosting iteration")
    axes[1].set_title("Gradient boosting loss convergence")
    fig.tight_layout()
    save(fig, "13_model")
    return saved


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="reports/figures")
    a = ap.parse_args()
    for p in main(Path(a.artifacts), Path(a.out)):
        print(p)
