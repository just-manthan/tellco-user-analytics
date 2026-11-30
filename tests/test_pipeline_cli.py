import json

import pandas as pd

from tellco import cli
from tellco import config as C
from tellco.data import save_synthetic
from tellco.feature_store import FeatureStore
from tellco.pipeline import run_pipeline


def test_pipeline_synthetic(tmp_path):
    s = run_pipeline(synthetic=True, artifact_dir=tmp_path / "art", feature_store_path=tmp_path / "fs.db",
                     use_mlflow=False, n_synthetic=1500, elbow_max_k=5)
    art = tmp_path / "art"
    assert s["is_synthetic"] and s["n_users"] > 0
    for rel in ["summary.json", "overview/top_handsets.csv", "engagement/elbow.csv",
                "experience/cluster_description.csv", "satisfaction/final_user_scores.csv",
                "models/satisfaction_model.joblib", "tracking/model_runs.csv"]:
        assert (art / rel).exists(), rel
    assert json.loads((art / "summary.json").read_text())["best_model"] == s["best_model"]
    with FeatureStore(tmp_path / "fs.db") as fs:
        assert set(fs.list_groups()["name"]) == {"user_overview", "user_engagement",
                                                  "user_experience", "user_satisfaction"}


def test_pipeline_from_file(tmp_path):
    path = save_synthetic(tmp_path / "raw.csv", n_sessions=1200, n_users=300)
    s = run_pipeline(path, artifact_dir=tmp_path / "a", feature_store_path=tmp_path / "f.db",
                     use_mlflow=False, elbow_max_k=4)
    assert s["data_source"] == "raw.csv" and not s["is_synthetic"]


def test_cli_synth_run_predict(tmp_path, capsys, monkeypatch):
    raw = tmp_path / "raw.csv"
    assert cli.main(["synth", str(raw), "--sessions", "1000", "--users", "250"]) == 0
    art = tmp_path / "art"
    assert cli.main(["run", "--data", str(raw), "--artifacts", str(art),
                     "--feature-store", str(tmp_path / "fs.db"), "--no-mlflow"]) == 0
    scores = pd.read_parquet(art / "satisfaction" / "user_scores.parquet").head(5)
    inp = tmp_path / "in.csv"
    scores.to_csv(inp, index=False)
    out = tmp_path / "pred.csv"
    assert cli.main(["predict", str(inp), "--model", str(art / "models" / "satisfaction_model.joblib"),
                     "--output", str(out)]) == 0
    assert "predicted_satisfaction" in pd.read_csv(out).columns

    # no data given and no default file -> falls back to synthetic
    monkeypatch.setattr(C, "DEFAULT_RAW_DATA", tmp_path / "missing.xlsx")
    assert cli.main(["run", "--artifacts", str(tmp_path / "b"), "--feature-store",
                     str(tmp_path / "g.db"), "--no-mlflow", "--n-synthetic", "1000"]) == 0
    assert "synthetic" in capsys.readouterr().out
