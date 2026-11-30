# TellCo User Analytics

[![CI/CD](https://github.com/just-manthan/tellco-user-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/just-manthan/tellco-user-analytics/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)
![Coverage](https://img.shields.io/badge/coverage-99%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Due-diligence analytics for **TellCo**, a mobile operator in the Republic of Pefkakia. An investor wants
to know whether TellCo is worth buying. This project analyses one month of **xDR (data session detail
record)** data and answers that question through four analyses:

| # | Analysis | Question answered |
|---|----------|-------------------|
| 1 | **User overview** | Which handsets and apps do customers use, and how do they behave? |
| 2 | **User engagement** | How engaged is each customer, and which groups exist? |
| 3 | **User experience** | How good is the network experience (TCP, RTT, throughput) per customer and handset? |
| 4 | **User satisfaction** | How satisfied is each customer, and can we predict it? |

**🔗 Live dashboard:** https://tellco-user-analytics-foznlzehwzghbu3nqyxa2t.streamlit.app

It ships as an installable Python package with a Streamlit dashboard, a versioned feature store, MLflow
model tracking, unit tests (≈99 % coverage), GitHub Actions CI/CD and a Dockerfile.

![Dashboard](docs/dashboard_home.png)

## Key findings (real TellCo extract)

| | |
|---|---|
| Data | 150,001 xDR sessions → 148,935 after cleaning, **106,856 customers**, **73.8 TB** in one month |
| Devices | Apple 39.9 %, Samsung 27.2 %, Huawei 23.1 % of sessions (90 % together). The #1 device is the **Huawei B528S-23A 4G home router** (13.2 %) |
| Apps | **Gaming** and **Other** carry 94 % of app traffic; YouTube and Netflix follow at 2.5 % each |
| Engagement | 73 % of customers had only one session. k-means (k = 3, confirmed by the elbow) gives 80,812 low / 21,947 medium / 4,097 high-engagement users; the top 3.8 % generate 13 % of traffic |
| Experience | Median throughput is **123 kbps on phones vs 34,351 kbps on home routers**. 2,170 users are in the poor-experience cluster (RTT ≈ 814 ms) |
| Satisfaction | k = 2 splits 9,109 more-satisfied from 97,747 less-satisfied users, mainly by engagement. Gradient boosting predicts the score with test R² = 0.995 |
| Recommendation | **Conditional buy**: demand is strong, but engagement is shallow and phone throughput is low, so the price should also fund a network upgrade |

The full 20-slide deck is in [`reports/TellCo_findings.pptx`](reports/TellCo_findings.pptx).

---

## Project structure

```
tellco-user-analytics/
├── src/tellco/                 # pip-installable package
│   ├── config.py               # column names, app groups, defaults
│   ├── data.py                 # loader, schema validation, synthetic xDR generator
│   ├── cleaning.py             # reusable cleaning: missing values, outliers, totals
│   ├── overview.py             # Task 1 – handsets, per-user aggregation, EDA, PCA
│   ├── engagement.py           # Task 2 – engagement metrics, k-means, elbow
│   ├── experience.py           # Task 3 – TCP/RTT/throughput, per-handset, k-means
│   ├── satisfaction.py         # Task 4 – scores, regression, k=2 clustering, export
│   ├── feature_store.py        # versioned SQLite feature store
│   ├── tracking.py             # MLflow + CSV run tracking (Task 4.7)
│   ├── pipeline.py             # end-to-end orchestration
│   └── cli.py                  # `tellco` command
├── dashboard/app.py            # Streamlit dashboard (8 pages)
├── scripts/
│   ├── make_figures.py         # static PNG charts for the slides
│   └── make_slides.py          # 20-slide findings deck (.pptx) built from the results
├── reports/                    # TellCo_findings.pptx + figures/
├── docs/                       # dashboard & model-tracking screenshots
├── tests/                      # pytest suite (51 tests)
├── data/raw/                   # put telcom_data.xlsx here (git-ignored)
├── artifacts/                  # pipeline outputs read by the dashboard
├── feature_store/              # features.db (git-ignored)
├── .github/workflows/ci.yml    # lint → test (3.10–3.12) → wheel → Docker image
├── Dockerfile · docker-compose.yml · Makefile · pyproject.toml
```

## Quick start

```bash
git clone https://github.com/just-manthan/tellco-user-analytics.git
cd tellco-user-analytics
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[all]"
```

### 1. Get the data
Download `telcom_data.xlsx` (the TellCo xDR extract, ≈53 MB) and save it as
`data/raw/telcom_data.xlsx`. It is git-ignored on purpose: the file is large and holds customer data.

No data yet? Every command also works on **synthetic data**, which has exactly the same 55 columns:
`tellco run --synthetic`.

### 2. Run the whole analysis
```bash
tellco run --data data/raw/telcom_data.xlsx     # ≈1–2 min (reading the Excel file is the slow part)
```
This runs every task, then writes all tables to `artifacts/`, the feature groups to
`feature_store/features.db`, the models to `artifacts/models/` and the tracked runs to
`artifacts/tracking/`.

### 3. Open the dashboard
```bash
streamlit run dashboard/app.py                  # http://localhost:8501
```

### 4. Build the slides
```bash
python scripts/make_figures.py                  # → reports/figures/*.png
python scripts/make_slides.py --dashboard-url <your streamlit url>   # → reports/TellCo_findings.pptx
```
Or simply run `make report` to do steps 2 and 4 together. Every number on the slides is read from
`artifacts/`, so the deck always matches the latest run. Slide 19 uses `reports/figures/dashboard.png` as the
dashboard screenshot.

## Where each task's output lives

| Task | Code | Outputs in `artifacts/` |
|------|------|-------------------------|
| 1 – top 10 handsets, top 3 manufacturers, top 5 per manufacturer | `overview.top_*` | `overview/top_*.csv` |
| 1.1 – per-user sessions, duration, DL/UL, per-app volume | `overview.aggregate_user_overview` | `overview/user_overview.parquet` |
| 1.2 – variables & dtypes, basic metrics, dispersion | `overview.describe_variables / basic_metrics / dispersion` | `overview/variables.csv`, `basic_metrics.csv`, `dispersion.csv` |
| 1.2 – missing values & outliers (replaced by mean) | `cleaning.clean_xdr` | `overview/missing_report.csv`, `outlier_report.csv` |
| 1.2 – bivariate (each app vs total) | `overview.app_vs_total_correlation` | `overview/app_vs_total.csv` |
| 1.2 – top 5 duration deciles | `overview.decile_segmentation` | `overview/deciles.csv` |
| 1.2 – correlation matrix, PCA | `overview.app_correlation_matrix / pca_analysis` | `overview/app_correlation.csv`, `pca_*.csv` |
| 2.1 – top 10 per engagement metric | `engagement.top_n_per_metric` | `engagement/top10_*.csv` |
| 2.1 – normalise + k-means (k=3), cluster stats | `engagement.cluster_engagement / cluster_stats` | `engagement/user_engagement.parquet`, `cluster_stats.csv` |
| 2.1 – top 10 users per app, top 3 apps | `engagement.top_users_per_app / app_totals` | `engagement/top10_per_app.csv`, `app_totals.csv` |
| 2.1 – elbow method, optimal k | `engagement.elbow / optimal_k` | `engagement/elbow.csv`, `cluster_stats_optimal_k.csv` |
| 3.1 – per-customer TCP, RTT, throughput, handset | `experience.aggregate_experience` | `experience/user_experience.parquet` |
| 3.2 – top / bottom / most frequent values | `experience.top_bottom_frequent` | `experience/values_*.csv` |
| 3.3 – throughput & TCP per handset | `experience.per_handset` | `experience/throughput_per_handset.csv`, `tcp_per_handset.csv` |
| 3.4 – k-means (k=3) experience clusters | `experience.cluster_experience` | `experience/cluster_description.csv` |
| 4.1–4.2 – engagement, experience, satisfaction scores, top 10 | `satisfaction.*_scores` | `satisfaction/user_scores.parquet`, `top10_satisfied.csv` |
| 4.3 – regression model | `satisfaction.train_satisfaction_model` | `models/*.joblib`, `satisfaction/model_comparison.csv` |
| 4.4–4.5 – k-means (k=2), averages per cluster | `satisfaction.cluster_scores / cluster_summary` | `satisfaction/cluster_summary.csv` |
| 4.6 – export the final table to a database | `satisfaction.export_scores` | `satisfaction/final_user_scores.csv` + `tellco.db` (or MySQL) |
| 4.7 – model tracking | `tracking.ExperimentTracker` | `tracking/model_runs.csv`, `loss_*.csv`, `mlflow.db` |

## Method notes

* **Cleaning.** Rows without a customer number (MSISDN) are dropped, because an ID cannot be imputed.
  As the brief asks, numeric gaps are filled with the column **mean** and categorical gaps with the
  **mode**. Outliers (|z| > 3) are also replaced with the mean. IQR detection and median or clip
  replacement are available as options.
* **Engagement.** Each customer has three metrics: session frequency, total duration and total traffic.
  They are min-max normalised before k-means. Clusters are re-labelled so that `0 = least engaged`,
  which makes the results reproducible.
* **Experience.** Each customer gets the mean of TCP retransmission (DL+UL), RTT (DL+UL) and throughput
  (DL+UL), plus their most common handset. These are standardised before k-means. Clusters are
  re-labelled by a quality index (`−z(TCP) − z(RTT) + z(throughput)`), so `0 = worst experience`.
* **Scores.** The engagement score is the Euclidean distance from a customer to the least-engaged
  centroid. The experience score is the distance to the worst-experience centroid. Both are rescaled to
  0–100 so they can be averaged, and satisfaction is their mean.
* **Model.** Three models are compared: linear regression, random forest and gradient boosting. They
  predict satisfaction from the six raw metrics, and the model with the lowest test RMSE is kept.
  Because satisfaction is a formula of those same metrics, a very high R² is expected. The model's value
  is that it scores new customers without re-running the clustering.

## Feature store

```python
from tellco.feature_store import FeatureStore

with FeatureStore("feature_store/features.db") as fs:
    print(fs.list_groups())                       # user_overview, user_engagement, user_experience, user_satisfaction
    eng = fs.load("user_engagement")              # latest version
    sub = fs.load("user_satisfaction", features=["satisfaction_score"], entities=[33601001722])
    fs.save("my_features", df, entity="MSISDN/Number", description="...")   # → new version
```
Every save creates a new **version** and records metadata: entity key, feature list, row count,
creation time and tags.

## Model tracking (Task 4.7)

Each training run records the **code version** (git SHA), **start and end time**, **source**,
**parameters**, **metrics** (train and test RMSE, MAE and R², plus the per-iteration **loss
convergence** for gradient boosting) and **artifacts** (the model file and loss curve). Runs are logged
to MLflow and also to `artifacts/tracking/model_runs.csv`.

```bash
mlflow ui --backend-store-uri sqlite:///artifacts/tracking/mlflow.db    # http://localhost:5000
```
The **Model tracking** page of the dashboard shows the same runs. The **Predict** page serves the
deployed model.

![Model tracking](docs/model_tracking.png)

## Docker

```bash
docker build -t tellco-user-analytics .
docker run -p 8501:8501 tellco-user-analytics                      # dashboard
docker compose --profile pipeline run --rm pipeline                 # run the analysis on data/raw/
docker compose --profile tracking up mlflow                         # MLflow UI on :5000
```

## CI/CD

`.github/workflows/ci.yml` runs on every push and pull request:
1. **ruff** lint
2. **pytest** with coverage on Python 3.10, 3.11 and 3.12 (the build fails below 85 %)
3. a smoke run of the full pipeline on synthetic data
4. a **wheel** build
5. a **Docker** image build, which is pushed to `ghcr.io/<owner>/tellco-user-analytics` on `main`

## Deploy the dashboard (free)

1. Run the pipeline on the real data and commit the `artifacts/` folder.
2. Go to [share.streamlit.io](https://share.streamlit.io) → *New app* → choose this repo, branch `main`
   and the file `dashboard/app.py`.
3. Use the URL you get as the dashboard link for the submission and in `make_slides.py --dashboard-url`.

## Tests

```bash
pytest            # 51 tests, ≈99 % coverage
ruff check src tests dashboard scripts
```

## Limitations

* The data cover one month only, so there is no trend, seasonality or churn view. There is also no
  revenue or ARPU data.
* Mean imputation (required by the brief) shrinks variance. 59–64 % of the TCP retransmission values
  are missing, which flattens differences between handsets.
* In the extract, the per-app volumes add up to about 1.8× the `Total DL/UL` columns, so app shares are
  computed against the summed app volume.
* Satisfaction is defined from cluster distances, not from real survey or NPS labels.
* k-means assumes compact, round clusters and is sensitive to skewed data.

## License
MIT © Manthan Desai
