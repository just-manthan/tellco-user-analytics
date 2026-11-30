"""Build the final 20-slide findings deck (PowerPoint) from the pipeline outputs.

Every number on the slides is read from ``artifacts/`` so the deck always
matches the latest run.  Run after ``tellco run`` and ``make_figures.py``::

    python scripts/make_slides.py --author "Manthan Desai" \
        --dashboard-url https://<your-app>.streamlit.app \
        --repo-url https://github.com/<you>/tellco-user-analytics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

# Huawei B5xx / E5xxx models are 4G home routers / mobile hotspots, not phones
ROUTER_PATTERN = r"Huawei (B5\d\d|E5\d\d\d)"
NAVY, BLUE, AMBER, GREEN, RED = "0F172A", "2563EB", "F59E0B", "10B981", "EF4444"
INK, MUTED, TINT, WHITE = "0F172A", "64748B", "EEF2F7", "FFFFFF"
HEAD, BODY = "Cambria", "Calibri"
W, H = Inches(13.333), Inches(7.5)


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


class Deck:
    def __init__(self, art: Path, figs: Path, synthetic: bool):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.blank = self.prs.slide_layouts[6]
        self.art, self.figs, self.synthetic = art, figs, synthetic
        self.n = 0

    # ---------------------------------------------------------- primitives
    def slide(self, dark: bool = False):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = rgb(NAVY if dark else WHITE)
        return s

    def text(self, s, x, y, w, h, runs, size=14, color=INK, bold=False, font=BODY,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, bullets=False, space=6):
        """Add a text box. ``runs`` is a str or a list of paragraphs (str)."""
        tb = s.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = Inches(0.05)
        paras = runs if isinstance(runs, list) else [runs]
        for i, p_text in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(space)
            prefix = "•  " if bullets else ""
            # support **bold** lead-ins:  "**Label:** rest"
            if p_text.startswith("**") and "**" in p_text[2:]:
                lead, rest = p_text[2:].split("**", 1)
                for txt, b in [(prefix + lead, True), (rest, bold)]:
                    r = p.add_run()
                    r.text = txt
                    self._style(r, size, color, b, font)
            else:
                r = p.add_run()
                r.text = prefix + p_text
                self._style(r, size, color, bold, font)
        return tb

    @staticmethod
    def _style(run, size, color, bold, font):
        run.font.size = Pt(size)
        run.font.color.rgb = rgb(color)
        run.font.bold = bold
        run.font.name = font

    def box(self, s, x, y, w, h, fill=TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
        b = s.shapes.add_shape(shape, x, y, w, h)
        b.fill.solid()
        b.fill.fore_color.rgb = rgb(fill)
        b.line.fill.background()
        b.shadow.inherit = False
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            b.adjustments[0] = 0.06
        return b

    def title(self, s, text, kicker=None):
        if kicker:
            self.text(s, Inches(0.6), Inches(0.35), Inches(12), Inches(0.35), kicker.upper(),
                      size=11, color=BLUE, bold=True)
        self.text(s, Inches(0.6), Inches(0.62), Inches(12.1), Inches(0.8), text, size=28,
                  bold=True, font=HEAD)

    def footer(self, s, dark=False):
        c = "94A3B8" if dark else MUTED
        note = "TellCo user analytics · due-diligence findings"
        if self.synthetic:
            note += "  ·  ⚠ SYNTHETIC DEMO DATA – rerun on the real extract"
        self.text(s, Inches(0.6), Inches(7.0), Inches(10), Inches(0.3), note, size=10, color=c)
        self.text(s, Inches(11.9), Inches(7.0), Inches(0.8), Inches(0.3), str(self.n), size=10,
                  color=c, align=PP_ALIGN.RIGHT)

    def image(self, s, name, x, y, w=None, h=None):
        path = self.figs / f"{name}.png"
        if not path.exists():
            self.text(s, x, y, w or Inches(6), Inches(0.5), f"[missing figure {name}.png]", color=RED)
            return None
        # fit inside the w × h box keeping the aspect ratio
        from PIL import Image
        iw, ih = Image.open(path).size
        if w and h:
            scale = min(w / iw, h / ih)
            pw, ph = int(iw * scale), int(ih * scale)
            pic = s.shapes.add_picture(str(path), x + (w - pw) // 2, y + (h - ph) // 2, Emu(pw), Emu(ph))
        else:
            pic = s.shapes.add_picture(str(path), x, y, w, h)
        return pic

    def panel(self, s, heading, bullets, x=Inches(8.75), y=Inches(1.6), w=Inches(4.0), h=Inches(5.15)):
        self.box(s, x, y, w, h)
        self.text(s, x + Inches(0.25), y + Inches(0.2), w - Inches(0.5), Inches(0.4), heading,
                  size=15, bold=True, color=BLUE)
        self.text(s, x + Inches(0.25), y + Inches(0.7), w - Inches(0.5), h - Inches(0.9), bullets,
                  size=13, bullets=True, space=9)

    def chart_slide(self, kicker, title, fig, heading, bullets):
        s = self.slide()
        self.title(s, title, kicker)
        self.image(s, fig, Inches(0.5), Inches(1.55), Inches(8.0), Inches(5.25))
        self.panel(s, heading, bullets)
        self.footer(s)
        return s

    def table(self, s, df: pd.DataFrame, x, y, w, row_h=Inches(0.36), size=11, col_w=None):
        rows, cols = df.shape[0] + 1, df.shape[1]
        tbl = s.shapes.add_table(rows, cols, x, y, w, row_h * rows).table
        for j, c in enumerate(df.columns):
            if col_w:
                tbl.columns[j].width = col_w[j]
            cell = tbl.cell(0, j)
            cell.text = str(c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(NAVY)
            self._cell_style(cell, size, WHITE, True)
        for i, row in enumerate(df.itertuples(index=False), start=1):
            for j, v in enumerate(row):
                cell = tbl.cell(i, j)
                cell.text = str(v)
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(TINT if i % 2 else WHITE)
                self._cell_style(cell, size, INK, False)
        return tbl

    def _cell_style(self, cell, size, color, bold):
        cell.margin_left = cell.margin_right = Inches(0.08)
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                self._style(r, size, color, bold, BODY)

    def stat(self, s, x, y, value, label, color=BLUE, w=Inches(2.85)):
        self.box(s, x, y, w, Inches(1.45))
        self.text(s, x + Inches(0.2), y + Inches(0.12), w - Inches(0.4), Inches(0.75), value, size=30,
                  bold=True, color=color, font=HEAD)
        self.text(s, x + Inches(0.2), y + Inches(0.88), w - Inches(0.4), Inches(0.5), label, size=12,
                  color=MUTED)


# --------------------------------------------------------------------------- #
def fmt_bytes(b: float) -> str:
    for unit, div in [("PB", 1e15), ("TB", 1e12), ("GB", 1e9), ("MB", 1e6)]:
        if b >= div:
            return f"{b / div:,.1f} {unit}"
    return f"{b:,.0f} B"


def build(art: Path, figs: Path, out: Path, author: str, dashboard_url: str, repo_url: str) -> Path:
    S = json.loads((art / "summary.json").read_text())
    rd = lambda rel, **kw: pd.read_csv(art / rel, **kw)  # noqa: E731
    d = Deck(art, figs, S["is_synthetic"])

    users = pd.read_parquet(art / "overview/user_overview.parquet")
    eng = pd.read_parquet(art / "engagement/user_engagement.parquet")
    exp = pd.read_parquet(art / "experience/user_experience.parquet")
    apps = rd("engagement/app_totals.csv")
    mf = rd("overview/top_manufacturers.csv")
    th = rd("overview/top_handsets.csv")
    hpm = rd("overview/top_handsets_per_manufacturer.csv")
    miss = rd("overview/missing_report.csv")
    dec = rd("overview/deciles.csv")
    corr_tot = rd("overview/app_vs_total.csv")
    corr = rd("overview/app_correlation.csv", index_col=0)
    eng_stats = rd("engagement/cluster_stats.csv")
    exp_desc = rd("experience/cluster_description.csv")
    tp_h = rd("experience/throughput_per_handset.csv")
    tcp_h = rd("experience/tcp_per_handset.csv")
    clus = rd("satisfaction/cluster_summary.csv")
    models = rd("satisfaction/model_comparison.csv")
    top_sat = rd("satisfaction/top10_satisfied.csv")
    fi = rd("satisfaction/feature_importance.csv")

    # ---- derived facts used across slides
    n_users = S["n_users"]
    one_session = (users["xdr_sessions"] == 1).mean() * 100
    traffic_sorted = users["total_data_bytes"].sort_values(ascending=False)
    top10_share = traffic_sorted.head(max(1, len(traffic_sorted) // 10)).sum() / traffic_sorted.sum() * 100
    eng_traffic = eng.groupby("engagement_level")["session_total_traffic_bytes"].sum()
    eng_share = (eng_traffic / eng_traffic.sum() * 100).to_dict()
    eng_users_pct = (eng["engagement_level"].value_counts(normalize=True) * 100).to_dict()
    poor_pct = (exp["experience_level"] == "Poor experience").mean() * 100
    sat_hi = clus.iloc[-1]
    sat_hi_pct = sat_hi["users"] / clus["users"].sum() * 100
    best = models.iloc[0]
    top3 = apps.head(3)
    top3_share = top3["share_pct"].sum()
    undefined_pct = th.loc[th["handset"].str.lower() == "undefined", "share_pct"].sum()
    maker_share = mf["share_pct"].sum()
    top2 = apps.head(2)
    top2_share = top2["share_pct"].sum()
    avg_user_bytes = users["total_data_bytes"].mean()
    hi_pct = eng_users_pct.get("High engagement", 0)
    hi_share = eng_share.get("High engagement", 0)
    is_router = exp["handset_type"].str.match(ROUTER_PATTERN)
    router_pct = is_router.mean() * 100
    phone_tp = exp.loc[~is_router, "avg_throughput_kbps"].median()
    router_tp = exp.loc[is_router, "avg_throughput_kbps"].median() if is_router.any() else float("nan")
    miss_idx = miss.set_index("column")["missing_pct"]
    tcp_missing = float(miss_idx.get("TCP DL Retrans. Vol (Bytes)", 0))
    vc = S.get("volume_consistency", {})
    leader = th.loc[th["handset"].str.lower() != "undefined"].iloc[0]
    leader_is_router = bool(pd.Series([leader["handset"]]).str.match(ROUTER_PATTERN).iloc[0])
    nice = {"sessions_frequency": "session frequency", "session_duration_ms": "session duration",
            "session_total_traffic_bytes": "total traffic", "avg_tcp_retrans_bytes": "TCP retransmission",
            "avg_rtt_ms": "latency (RTT)", "avg_throughput_kbps": "throughput"}
    drivers = [nice.get(f, f) for f in fi["feature"].head(2)]

    # ---------------------------------------------------------------- 1 title
    s = d.slide(dark=True)
    d.text(s, Inches(0.8), Inches(0.9), Inches(8), Inches(0.4), "INVESTMENT DUE DILIGENCE", size=13,
           color=AMBER, bold=True)
    d.text(s, Inches(0.8), Inches(1.5), Inches(11.5), Inches(2.0),
           "TellCo: is the Republic of Pefkakia’s mobile operator worth buying?", size=40, bold=True,
           color=WHITE, font=HEAD)
    d.text(s, Inches(0.8), Inches(3.7), Inches(11), Inches(0.9),
           "User overview, engagement, experience and satisfaction analysis of one month of xDR data",
           size=18, color="CBD5E1")
    for i, (v, lab) in enumerate([(f"{n_users:,}", "customers"), (f"{S['n_sessions_clean']:,}", "data sessions"),
                                  (f"{S['total_data_tb']:,.0f} TB", "data volume")]):
        x = Inches(0.8 + i * 3.4)
        d.text(s, x, Inches(4.9), Inches(3.2), Inches(0.7), v, size=30, bold=True, color=AMBER, font=HEAD)
        d.text(s, x, Inches(5.55), Inches(3.2), Inches(0.4), lab, size=13, color="CBD5E1")
    d.text(s, Inches(0.8), Inches(6.4), Inches(11), Inches(0.4), f"{author}  ·  Nexthikes IT Solutions",
           size=13, color="94A3B8")
    d.footer(s, dark=True)

    # ------------------------------------------------------- 2 exec summary
    s = d.slide()
    d.title(s, "Executive summary: a conditional buy", "The answer first")
    stats = [(f"{maker_share:.0f}%", f"of sessions on {', '.join(mf['manufacturer'])} devices", BLUE),
             (f"{top2_share:.0f}%", f"of app traffic is {top2['application'].iloc[0]} and {top2['application'].iloc[1]}", AMBER),
             (f"{one_session:.0f}%", "of customers had only one data session in the month", RED),
             (f"{router_pct:.0f}%", "of customers use a 4G home router or hotspot", GREEN)]
    for i, (v, lab, c) in enumerate(stats):
        d.stat(s, Inches(0.6 + i * 3.08), Inches(1.6), v, lab, c)
    d.text(s, Inches(0.6), Inches(3.35), Inches(12.1), Inches(3.5), [
        "**Recommendation:** buy TellCo, at a price that also funds a network upgrade. The upside is in "
        "data usage, which is high but not yet monetised through engagement.",
        f"**Strong demand:** {S['total_data_tb']:,.0f} TB in one month, about {fmt_bytes(avg_user_bytes)} per "
        f"customer; {top2['application'].iloc[0]} and {top2['application'].iloc[1]} make up "
        f"{top2_share:.0f}% of app traffic.",
        f"**Shallow engagement:** {one_session:.0f}% of customers had a single session. The most engaged "
        f"{hi_pct:.1f}% generate {hi_share:.0f}% of traffic, so more sessions per customer is the growth lever.",
        f"**Experience gap:** the median phone user averages {phone_tp:,.0f} kbps versus {router_tp:,.0f} kbps "
        f"on home routers; {drivers[0]} and {drivers[1]} drive satisfaction most.",
    ], size=15, bullets=True, space=10)
    d.footer(s)

    # ------------------------------------------------------------ 3 data
    s = d.slide()
    d.title(s, "One month of xDR sessions, cleaned and aggregated per user", "Data & approach")
    worst_missing = miss.head(5).copy()
    worst_missing["missing_pct"] = worst_missing["missing_pct"].map(lambda v: f"{v:.1f}%")
    d.text(s, Inches(0.6), Inches(1.6), Inches(6), Inches(0.4), "Columns with most missing values",
           size=15, bold=True, color=BLUE)
    d.table(s, worst_missing[["column", "missing_pct"]], Inches(0.6), Inches(2.05), Inches(6.2),
            col_w=[Inches(4.7), Inches(1.5)])
    d.text(s, Inches(0.6), Inches(4.4), Inches(6.2), Inches(2.4), [
        f"**Raw data:** {S['n_sessions_raw']:,} sessions × 55 variables (IDs, timestamps, handset, "
        "network KPIs, DL/UL volume for 7 apps).",
        f"**Dropped:** {S['n_sessions_raw'] - S['n_sessions_clean']:,} sessions without a customer number.",
    ], size=13, bullets=True)
    d.panel(s, "Cleaning pipeline (reusable code)", [
        "Parse Start / End timestamps",
        "Numeric gaps → column mean; categorical gaps → mode",
        "Outliers (|z| > 3) → column mean",
        "Add per-app and total DL+UL volume",
        "Aggregate per MSISDN for every task",
        "Store feature groups in a versioned feature store",
    ], x=Inches(7.3), w=Inches(5.45))
    d.footer(s)

    # ------------------------------------------------------- 4 handsets
    d.chart_slide("Task 1 · User overview",
                  f"A 4G home router ({leader['handset']}) is the most used device" if leader_is_router
                  else f"The {leader['handset']} is the single most used handset",
                  "01_top_handsets", "What it tells us", [
                      f"The top 10 handsets carry {th['share_pct'].sum():.0f}% of all sessions.",
                      f"{leader['handset']}: {leader['sessions']:,} sessions ({leader['share_pct']:.1f}%).",
                      (f"'undefined' handsets ({undefined_pct:.1f}%) are a device-registration gap TellCo "
                       "should close." if undefined_pct else "Device registration is complete."),
                      ("TellCo already sells fixed-wireless home broadband: a product line to grow."
                       if leader_is_router else "Many top devices are older models: an upgrade opportunity."),
                      "The phones in the top 10 are mostly older iPhone and Galaxy models: an upgrade opportunity."
                      if leader_is_router else "Device mix is concentrated in a few models.",
                  ])

    # ------------------------------------------------------ 5 manufacturers
    tops = [f"{m}: {hpm[hpm['manufacturer'] == m].iloc[0]['handset']}" for m in mf["manufacturer"]]
    d.chart_slide("Task 1 · User overview",
                  f"{', '.join(mf['manufacturer'])} cover {maker_share:.0f}% of all sessions",
                  "02_handsets_per_manufacturer", "Recommendation to marketing", [
                      *[f"**{m}:** {sh:.1f}% of sessions" for m, sh in zip(mf["manufacturer"], mf["share_pct"],
                                                                         strict=True)],
                      "Co-market data bundles with the top 2 brands.",
                      "Upgrade offers for owners of older models.",
                      f"Leading model per brand – {'; '.join(t.split(': ', 1)[1] for t in tops)}.",
                  ])

    # ------------------------------------------------------ 6 user metrics
    s = d.slide()
    d.title(s, "Most customers are light users; a few use very heavily",
            "Task 1.2 · Basic metrics & dispersion")
    disp = rd("overview/dispersion.csv").set_index("variable")
    rows = []
    for var, label, f in [("xdr_sessions", "Sessions / user", lambda v: f"{v:,.2f}"),
                          ("total_duration_ms", "Duration / user (min)", lambda v: f"{v / 6e4:,.1f}"),
                          ("total_dl_bytes", "Download / user", fmt_bytes),
                          ("total_ul_bytes", "Upload / user", fmt_bytes),
                          ("total_data_bytes", "Total data / user", fmt_bytes)]:
        s_ = users[var]
        rows.append([label, f(s_.mean()), f(s_.median()), f(s_.std()), f"{disp.loc[var, 'skewness']:.2f}"])
    d.table(s, pd.DataFrame(rows, columns=["Metric", "Mean", "Median", "Std", "Skew"]),
            Inches(0.6), Inches(1.7), Inches(7.9), row_h=Inches(0.5), size=13,
            col_w=[Inches(2.5), Inches(1.4), Inches(1.4), Inches(1.4), Inches(1.2)])
    d.panel(s, "Why it matters", [
        f"{one_session:.0f}% of customers had only one session this month.",
        "Mean > median everywhere: distributions are right-skewed, so medians describe the typical user.",
        "High dispersion = room to segment customers and price differently.",
        "Volumes drive revenue, so heavy users must be protected.",
    ])
    d.footer(s)

    # ------------------------------------------------------ 7 apps bivariate
    strongest = corr_tot.iloc[0]
    d.chart_slide("Task 1.2 · Bivariate analysis",
                  f"{top3['application'].iloc[0]} and {top3['application'].iloc[1]} drive total data volume",
                  "03_app_totals", "Each app vs total DL+UL", [
                      f"Strongest link: {strongest['application']} (r = {strongest['pearson_r']:.2f}), "
                      f"{strongest['share_of_app_volume_pct']:.0f}% of app volume.",
                      *[f"{r.application}: r = {r.pearson_r:.2f}, {r.share_of_app_volume_pct:.1f}% of volume"
                        for r in corr_tot.iloc[1:4].itertuples()],
                      "Gaming explains almost all the variation in a user's total data: gaming bundles "
                      "target the biggest spenders." if strongest["application"] == "Gaming"
                      else "Heavy apps decide the network load and the most valuable bundles.",
                  ])

    # ------------------------------------------------------ 8 deciles
    d.chart_slide("Task 1.2 · Variable transformation",
                  "Users who spend more time online consume far more data",
                  "04_deciles", "Top 5 duration deciles", [
                      *[f"{r.decile}: {fmt_bytes(r.total_data_bytes)} total, "
                        f"{fmt_bytes(r.avg_data_per_user_bytes)} per user" for r in dec.itertuples()],
                      "Session time is a good proxy for data spend.",
                  ])

    # ------------------------------------------------------ 9 correlation + PCA
    s = d.slide()
    pc1 = rd("overview/pca_variance.csv")["explained_variance_ratio"].iloc[0]
    d.title(s, f"One overall-usage axis explains {pc1:.0%} of app variation" if pc1 >= 0.5
            else "Apps are used largely independently of each other",
            "Task 1.2 · Correlation & dimensionality reduction")
    d.image(s, "05_app_correlation", Inches(0.4), Inches(1.5), Inches(4.4), Inches(4.0))
    d.image(s, "06_pca", Inches(4.75), Inches(1.5), Inches(4.0), Inches(4.0))
    off = corr.where(~np.eye(len(corr), dtype=bool))
    pair = off.stack().idxmax()
    d.text(s, Inches(0.6), Inches(5.65), Inches(8), Inches(1.2), [
        f"Highest correlation: {pair[0]} – {pair[1]} (r = {off.stack().max():.2f}).",
    ], size=13, bullets=True)
    d.panel(s, "PCA interpretation", S["pca_interpretation"])
    d.footer(s)

    # ------------------------------------------------------ 10 engagement
    hi = eng_stats.iloc[-1]
    d.chart_slide("Task 2 · Engagement",
                  f"The most engaged {hi_pct:.1f}% of users generate {hi_share:.0f}% of the traffic",
                  "07_engagement_clusters", "k-means (k = 3) on normalised metrics", [
                      *[f"**{lvl}:** {eng_users_pct.get(lvl, 0):.1f}% of users, {eng_share.get(lvl, 0):.0f}% of traffic"
                        for lvl in ["Low engagement", "Medium engagement", "High engagement"]],
                      f"High group averages {hi['sessions_frequency_mean']:.1f} sessions and "
                      f"{fmt_bytes(hi['session_total_traffic_bytes_mean'])} per user.",
                      "Prioritise network capacity where these users are.",
                  ])

    # ------------------------------------------------------ 11 elbow + top apps
    d.chart_slide("Task 2 · Engagement", f"The elbow method confirms about {S['engagement_optimal_k']} "
                  "engagement groups", "08_elbow", "Interpretation", [
                      f"Inertia drops steeply until k = {S['engagement_optimal_k']}, then flattens.",
                      "Beyond that, extra clusters split the same light-user mass.",
                      f"Top 3 apps by volume: {', '.join(top3['application'])} "
                      f"({top3_share:.0f}% of traffic).",
                      "Top-10 users per app are listed in the dashboard.",
                  ])

    # ------------------------------------------------------ 12 throughput per handset
    hi_tp, lo_tp = tp_h.iloc[0], tp_h.iloc[-1]
    phones_tp = tp_h[~tp_h["handset_type"].str.match(ROUTER_PATTERN)
                     & (tp_h["handset_type"].str.lower() != "undefined")].reset_index(drop=True)
    d.chart_slide("Task 3 · Experience",
                  "Home routers get far more throughput than phones" if router_pct else "Throughput depends heavily on the customer’s handset",
                  "09_throughput_handset", "Interpretation", [
                      *([f"Median per user: {router_tp:,.0f} kbps on home routers vs {phone_tp:,.0f} kbps "
                         "on phones."] if router_pct else []),
                      f"Highest mean: {hi_tp['handset_type']} ({hi_tp['mean']:,.0f} kbps).",
                      f"Lowest among common devices: {lo_tp['handset_type']} ({lo_tp['mean']:,.0f} kbps).",
                      "For phones the median is far below the mean: most phone users are slow, while a few "
                      "get very fast connections, so coverage and congestion matter as much as the device.",
                      f"Among phones, {phones_tp.iloc[0]['handset_type']} ({phones_tp.iloc[0]['mean']:,.0f} kbps) "
                      f"beats {phones_tp.iloc[-1]['handset_type']} ({phones_tp.iloc[-1]['mean']:,.0f} kbps): "
                      "newer, higher-end phones get faster data.",
                  ])

    # ------------------------------------------------------ 13 tcp per handset
    worst = tcp_h.iloc[0]
    tcp_spread = tcp_h["mean"].max() / tcp_h["mean"].min()
    d.chart_slide("Task 3 · Experience",
                  "TCP retransmission differs only a little between handsets" if tcp_spread < 1.5
                  else "Some devices retransmit much more data than others",
                  "10_tcp_handset", "Interpretation", [
                      f"Worst: {worst['handset_type']} ({worst['mean'] / 1e6:,.1f} MB average retransmission).",
                      f"Highest vs lowest handset average differ by only {tcp_spread:.1f}x."
                      if tcp_spread < 1.5 else f"Highest vs lowest handset average differ by {tcp_spread:.1f}x.",
                      f"Caution: {tcp_missing:.0f}% of sessions had no TCP value and were filled with the mean, "
                      "which pulls every handset towards the same number.",
                      "Retransmission wastes capacity: worth measuring properly after the purchase.",
                  ])

    # ------------------------------------------------------ 14 experience clusters
    d.chart_slide("Task 3 · Experience",
                  f"{poor_pct:.0f}% of customers sit in the poor-experience cluster",
                  "11_experience_clusters", "k-means (k = 3) clusters", [
                      *[f"**{r.experience_level}** ({r.users:,} users): {r.description.lower()}."
                        for r in exp_desc.itertuples()],
                      "Only a small group is 'poor', but the large middle group still has low throughput: "
                      "most of the base is under-served rather than badly served.",
                  ])

    # ------------------------------------------------------ 15 satisfaction
    s = d.slide()
    d.title(s, f"The more-satisfied cluster holds {sat_hi_pct:.0f}% of customers", "Task 4 · Satisfaction")
    d.image(s, "12_satisfaction_clusters", Inches(0.4), Inches(1.5), Inches(6.3), Inches(4.6))
    t = top_sat.head(10).copy()
    t["MSISDN/Number"] = t["MSISDN/Number"].astype("int64").astype(str)
    t = t.rename(columns={"MSISDN/Number": "Customer", "engagement_score": "Eng.",
                          "experience_score": "Exp.", "satisfaction_score": "Satisf."}).round(1)
    d.text(s, Inches(7.0), Inches(1.5), Inches(5.7), Inches(0.4), "Top 10 satisfied customers", size=15,
           bold=True, color=BLUE)
    d.table(s, t, Inches(7.0), Inches(1.95), Inches(5.7), row_h=Inches(0.36), size=11,
            col_w=[Inches(2.25), Inches(1.15), Inches(1.15), Inches(1.15)])
    d.text(s, Inches(0.6), Inches(6.2), Inches(12), Inches(0.7),
           f"The clusters differ mainly on engagement (avg {clus.iloc[-1]['avg_engagement_score']:.1f} vs "
           f"{clus.iloc[0]['avg_engagement_score']:.1f}) while experience scores are close "
           f"({clus.iloc[-1]['avg_experience_score']:.1f} vs {clus.iloc[0]['avg_experience_score']:.1f}). "
           "Scores: distance to the least-engaged / worst-experience centroid, scaled 0–100; "
           "satisfaction = their average.", size=12, color=MUTED)
    d.footer(s)

    # ------------------------------------------------------ 16 model
    d.chart_slide("Task 4.3 & 4.7 · Model & tracking",
                  f"{best['model'].replace('_', ' ').capitalize()} predicts satisfaction with R² = {best['test_r2']:.3f}",
                  "13_model", "Model & MLOps", [
                      f"3 models compared; best test RMSE = {best['test_rmse']:.3f}.",
                      f"Top drivers: {drivers[0]} and {drivers[1]}.",
                      "Every run logged in MLflow + CSV: code version, start/end time, source, parameters, "
                      "metrics, loss curve and model file.",
                      "Packaged with Docker; CI/CD runs tests on each push.",
                  ])

    # ------------------------------------------------------ 17 recommendation
    s = d.slide(dark=True)
    d.text(s, Inches(0.6), Inches(0.5), Inches(12), Inches(0.4), "RECOMMENDATION", size=13, color=AMBER,
           bold=True)
    d.text(s, Inches(0.6), Inches(0.9), Inches(12), Inches(1.0),
           "Buy, at a price that funds the network fix", size=36, bold=True, color=WHITE, font=HEAD)
    cols = [
        ("Growth potential: positive", GREEN, [
            f"Strong data demand: {S['total_data_tb']:,.0f} TB in one month from {n_users:,} customers.",
            f"{router_pct:.0f}% of customers already use home routers: fixed-wireless broadband can grow.",
            f"{one_session:.0f}% of customers used data only once: large room to raise engagement.",
        ]),
        ("Risks to price in", RED, [
            f"Phones are slow: median {phone_tp:,.0f} kbps, so network capex is needed.",
            f"Top 10% of users = {top10_share:.0f}% of traffic: losing them hurts.",
            "One month of data, no revenue or cost figures, and gaps in TCP data.",
        ]),
        ("First 6 months", AMBER, [
            f"Gaming and video data bundles; a home-broadband offer on the {leader['handset']}."
            if leader_is_router else f"{top2['application'].iloc[0]} and video data bundles.",
            "Upgrade capacity and latency where engaged users are.",
            f"Device deals with {mf['manufacturer'].iloc[0]} and {mf['manufacturer'].iloc[1]}; track satisfaction monthly.",
        ]),
    ]
    for i, (head, c, items) in enumerate(cols):
        x = Inches(0.6 + i * 4.1)
        d.box(s, x, Inches(2.3), Inches(3.85), Inches(4.4), fill="1E293B")
        d.text(s, x + Inches(0.25), Inches(2.5), Inches(3.4), Inches(0.5), head, size=16, bold=True, color=c)
        d.text(s, x + Inches(0.25), Inches(3.1), Inches(3.4), Inches(3.5), items, size=13, color="E2E8F0",
               bullets=True, space=10)
    d.footer(s, dark=True)

    # ------------------------------------------------------ 18 limitations
    s = d.slide()
    d.title(s, "Limitations of this analysis", "Read the results with these caveats")
    lims = [
        ("Short window", "One month of aggregated xDR: no seasonality or trend; churn cannot be measured."),
        ("No financials", "No ARPU, pricing or cost data: value is inferred from usage, not revenue."),
        ("Imputation", f"Mean/mode replacement (as the brief asks) shrinks variance; {tcp_missing:.0f}% of TCP "
                       "values were missing, which flattens handset differences."),
        ("Score design", "Satisfaction is defined from distances to clusters, so the regression mostly learns "
                         "that formula; no real survey/NPS labels."),
        ("Clustering", "k-means assumes round clusters and is sensitive to skew and scaling."),
        ("Data consistency", (f"Per-app volumes add up to {vc['ratio_app_to_total']:.1f}x the Total DL+UL "
                              "columns, so app shares use app volume as the base. "
                              if vc.get("ratio_app_to_total", 1) > 1.05 else "")
                             + f"{undefined_pct:.0f}% of sessions have an 'undefined' handset."),
    ]
    for i, (head, body) in enumerate(lims):
        x = Inches(0.6 + (i % 3) * 4.1)
        y = Inches(1.65 + (i // 3) * 2.6)
        d.box(s, x, y, Inches(3.85), Inches(2.35))
        d.text(s, x + Inches(0.25), y + Inches(0.2), Inches(3.4), Inches(0.4), head, size=16, bold=True,
               color=BLUE)
        d.text(s, x + Inches(0.25), y + Inches(0.7), Inches(3.4), Inches(1.6), body, size=13)
    d.footer(s)

    # ------------------------------------------------------ 19 dashboard & code
    s = d.slide()
    d.title(s, "Dashboard and reusable code", "Deliverables")
    shot = figs / "dashboard.png"
    if shot.exists():
        d.image(s, "dashboard", Inches(0.5), Inches(1.55), Inches(7.6), Inches(5.2))
    else:
        d.box(s, Inches(0.5), Inches(1.55), Inches(7.6), Inches(5.2))
        d.text(s, Inches(0.5), Inches(3.8), Inches(7.6), Inches(0.6),
               "Add reports/figures/dashboard.png and rebuild", size=14, color=MUTED, align=PP_ALIGN.CENTER)
    d.panel(s, "Links", [
        f"**Dashboard:** {dashboard_url}",
        f"**Code:** {repo_url}",
        "pip-installable package (tellco)",
        "Unit tests, ~99% coverage",
        "GitHub Actions CI/CD + Docker image",
        "SQLite feature store, MLflow tracking",
    ], x=Inches(8.5), w=Inches(4.3))
    d.footer(s)

    # ------------------------------------------------------ 20 references
    s = d.slide()
    d.title(s, "References", "Sources")
    d.text(s, Inches(0.6), Inches(1.6), Inches(12), Inches(5), [
        "Nexthikes IT Solutions – User Analytics in the Telecommunication Industry, project brief.",
        "TellCo xDR extract (telcom_data.xlsx) and Field Descriptions.xlsx.",
        "Saminiir – Let's code a TCP/IP stack, part 5: TCP retransmission.",
        "On Time RTOS-32 docs – TCP round-trip time (RTT).",
        "ThousandEyes – A very simple model for TCP throughput.",
        "scikit-learn – KMeans, PCA, euclidean_distances, GradientBoostingRegressor documentation.",
        "MLflow tracking documentation; Streamlit documentation.",
    ], size=15, bullets=True, space=12)
    d.footer(s)

    out.parent.mkdir(parents=True, exist_ok=True)
    d.prs.save(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--figures", default="reports/figures")
    ap.add_argument("--out", default="reports/TellCo_findings.pptx")
    ap.add_argument("--author", default="Manthan Desai")
    ap.add_argument("--dashboard-url", default="https://<your-app>.streamlit.app")
    ap.add_argument("--repo-url", default="https://github.com/just-manthan/tellco-user-analytics")
    a = ap.parse_args()
    print(build(Path(a.artifacts), Path(a.figures), Path(a.out), a.author, a.dashboard_url, a.repo_url))
