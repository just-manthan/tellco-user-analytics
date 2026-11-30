import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from tellco import config as C
from tellco import satisfaction as S
from tellco.feature_store import FeatureStore
from tellco.tracking import ExperimentTracker, git_commit


@pytest.fixture(scope="module")
def sat_df(eng_result, exp_result):
    df = S.satisfaction_table(S.engagement_scores(eng_result), S.experience_scores(exp_result))
    return S.cluster_scores(df, k=2)


def test_distance_to_centroid():
    d = S.distance_to_centroid(np.array([[0, 0], [3, 4]]), np.array([0, 0]))
    assert d.tolist() == [0, 5]


def test_rescale():
    assert S.rescale_0_100([2, 4, 6]).tolist() == [0, 50, 100]
    assert S.rescale_0_100([3, 3]).tolist() == [0, 0]


def test_scores(sat_df):
    for col in ["engagement_score", "experience_score", "satisfaction_score"]:
        assert sat_df[col].between(0, 100).all()
    assert np.allclose(sat_df["satisfaction_score"],
                       (sat_df["engagement_score"] + sat_df["experience_score"]) / 2)
    top = S.top_satisfied(sat_df)
    assert len(top) == 10 and top["satisfaction_score"].is_monotonic_decreasing


def test_least_engaged_users_score_low(sat_df, eng_result):
    low = sat_df.merge(eng_result["users"][[C.MSISDN, "engagement_cluster"]], on=C.MSISDN)
    m = low.groupby("engagement_cluster")["engagement_score"].mean()
    assert m.idxmin() == 0


def test_cluster_summary(sat_df):
    summ = S.cluster_summary(sat_df)
    assert summ["users"].sum() == len(sat_df)
    assert summ["avg_satisfaction_score"].is_monotonic_increasing


def test_train_model_with_tracking(sat_df, tmp_path):
    tracker = ExperimentTracker(log_dir=tmp_path / "trk", use_mlflow=False)
    res = S.train_satisfaction_model(sat_df, tracker=tracker, model_dir=tmp_path / "models")
    assert set(res["results"]["model"]) == {"linear_regression", "random_forest", "gradient_boosting"}
    assert res["results"]["test_r2"].max() > 0.5
    assert res["model_path"].exists()
    bundle = S.load_model(res["model_path"])
    preds = S.predict(bundle, sat_df.head(5))
    assert preds.shape == (5,)
    assert len(res["feature_importance"]) == len(S.FEATURES)

    runs = pd.read_csv(tmp_path / "trk" / "model_runs.csv")
    assert len(runs) == 3 and (runs["status"] == "FINISHED").all()
    gb = runs[runs["run_name"] == "gradient_boosting"].iloc[0]
    metrics = json.loads(gb["metrics"])
    assert "train_loss_final" in metrics and "test_rmse" in metrics
    assert any("loss_gradient_boosting" in a for a in json.loads(gb["artifacts"]))


def test_train_without_tracker(sat_df, tmp_path):
    from sklearn.linear_model import Ridge
    res = S.train_satisfaction_model(sat_df, models={"ridge": Ridge()}, model_dir=tmp_path)
    assert res["best_model"] == "ridge"


def test_export_scores(sat_df, tmp_path):
    out = S.export_scores(sat_df, csv_path=tmp_path / "s.csv", db_url=str(tmp_path / "t.db"))
    csv = pd.read_csv(out["csv"])
    assert list(csv.columns[:4]) == ["msisdn", "engagement_score", "experience_score", "satisfaction_score"]
    with sqlite3.connect(tmp_path / "t.db") as conn:
        n = conn.execute("SELECT COUNT(*) FROM user_satisfaction").fetchone()[0]
    assert n == len(sat_df)
    out2 = S.export_scores(sat_df, db_url=f"sqlite:///{tmp_path / 'u.db'}")
    assert "db" in out2 and "csv" not in out2


# ----------------------------------------------------------- feature store
def test_feature_store_roundtrip(tmp_path, sat_df):
    with FeatureStore(tmp_path / "fs.db") as fs:
        v1 = fs.save("scores", sat_df.drop(columns="handset_type"), C.MSISDN, "test", {"k": 1})
        v2 = fs.save("scores", sat_df.drop(columns="handset_type").head(10), C.MSISDN)
        assert (v1, v2) == (1, 2)
        assert len(fs.load("scores")) == 10
        assert len(fs.load("scores", version=1)) == len(sat_df)
        sub = fs.load("scores", version=1, features=["satisfaction_score"],
                      entities=sat_df[C.MSISDN].head(3).tolist())
        assert sub.shape == (3, 2)
        meta = fs.metadata("scores", 1)
        assert meta["tags"] == {"k": 1} and meta["n_rows"] == len(sat_df)
        assert len(fs.list_groups()) == 2
        fs.delete("scores", 2)
        assert fs.latest_version("scores") == 1


def test_feature_store_errors(tmp_path):
    fs = FeatureStore(":memory:")
    df = pd.DataFrame({"id": [1, 1], "x": [1, 2]})
    with pytest.raises(ValueError):
        fs.save("bad name", df, "id")
    with pytest.raises(KeyError):
        fs.save("g", df, "missing")
    with pytest.raises(ValueError):
        fs.save("g", df, "id")
    with pytest.raises(KeyError):
        fs.load("nope")
    fs.save("g", pd.DataFrame({"id": [1], "x": [1]}), "id")
    with pytest.raises(KeyError):
        fs.load("g", features=["zzz"])
    with pytest.raises(KeyError):
        fs.metadata("g", 9)
    fs.close()


# --------------------------------------------------------------- tracking
def test_tracker_failed_run(tmp_path):
    tr = ExperimentTracker(log_dir=tmp_path, use_mlflow=False)
    with pytest.raises(RuntimeError), tr.start_run("boom") as run:
        run.log_param("a", 1)
        raise RuntimeError("x")
    runs = pd.read_csv(tmp_path / "model_runs.csv")
    assert runs.iloc[0]["status"] == "FAILED"


def test_tracker_with_mlflow(tmp_path):
    pytest.importorskip("mlflow")
    tr = ExperimentTracker(log_dir=tmp_path, use_mlflow=True,
                           tracking_uri=f"sqlite:///{tmp_path / 'm.db'}")
    art = tmp_path / "a.txt"
    art.write_text("hi")
    with tr.start_run("mlf") as run:
        run.log_params({"p": 1})
        run.log_metrics({"m": 0.5})
        run.log_metric("loss", 1.0, step=1)
        run.log_artifact(art)
    assert (tmp_path / "model_runs.csv").exists()


def test_git_commit_env(monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "abcdef1234567")
    assert git_commit() == "abcdef1"
    monkeypatch.delenv("GITHUB_SHA")
    assert isinstance(git_commit(), str)
