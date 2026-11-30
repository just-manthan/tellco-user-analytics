"""Model tracking (Task 4.7).

Every training run records code version, start/end time, source, parameters,
metrics (including the per-iteration loss curve) and artifacts.  Runs are
logged to MLflow when it is installed and *always* appended to a plain CSV
file so the tracking report is available even without an MLflow server.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

try:  # pragma: no cover - exercised only when mlflow is installed
    import mlflow
    _HAS_MLFLOW = True
except ImportError:  # pragma: no cover
    mlflow = None
    _HAS_MLFLOW = False

CSV_FIELDS = ["run_id", "run_name", "experiment", "code_version", "source", "start_time",
              "end_time", "duration_s", "status", "params", "metrics", "artifacts"]


def source_hash() -> str:
    """Content hash of the package source files – a code version that works
    even outside a git repository (e.g. in a Docker image)."""
    h = hashlib.sha1()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        h.update(path.read_bytes())
    return h.hexdigest()[:7]


def git_commit() -> str:
    """Short git SHA (``src-<hash>`` of the package source when not in a git repo
    or before the first commit)."""
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha[:7]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return f"src-{source_hash()}"


@dataclass
class Run:
    run_name: str
    experiment: str
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    params: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    metric_history: dict = field(default_factory=dict)
    artifacts: list = field(default_factory=list)
    start_time: datetime | None = None
    end_time: datetime | None = None
    status: str = "RUNNING"

    def log_param(self, key: str, value) -> None:
        self.params[key] = value
        if _HAS_MLFLOW and mlflow.active_run():
            mlflow.log_param(key, value)

    def log_params(self, params: dict) -> None:
        for k, v in params.items():
            self.log_param(k, v)

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        value = float(value)
        if step is None:
            self.metrics[key] = value
        else:
            self.metric_history.setdefault(key, []).append((step, value))
            self.metrics[f"{key}_final"] = value
        if _HAS_MLFLOW and mlflow.active_run():
            mlflow.log_metric(key, value, step=step)

    def log_metrics(self, metrics: dict) -> None:
        for k, v in metrics.items():
            self.log_metric(k, v)

    def log_artifact(self, path: str | Path) -> None:
        self.artifacts.append(str(path))
        if _HAS_MLFLOW and mlflow.active_run() and Path(path).exists():
            mlflow.log_artifact(str(path))


class ExperimentTracker:
    """Light wrapper around MLflow with a CSV fallback."""

    def __init__(self, experiment: str = "tellco-satisfaction", log_dir: str | Path = "artifacts/tracking",
                 tracking_uri: str | None = None, use_mlflow: bool = True):
        self.experiment = experiment
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / "model_runs.csv"
        self.use_mlflow = use_mlflow and _HAS_MLFLOW
        if self.use_mlflow:
            uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") \
                or f"sqlite:///{(self.log_dir / 'mlflow.db').resolve()}"
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)

    @contextmanager
    def start_run(self, run_name: str, source: str | None = None):
        run = Run(run_name=run_name, experiment=self.experiment)
        run.start_time = datetime.now(timezone.utc)
        source = source or Path(sys.argv[0]).name or "python"
        ctx = mlflow.start_run(run_name=run_name) if self.use_mlflow else _nullcontext()
        with ctx as active:
            if self.use_mlflow and active is not None:
                run.run_id = active.info.run_id[:12]
                mlflow.set_tags({"code_version": git_commit(), "source": source})
            try:
                yield run
                run.status = "FINISHED"
            except Exception:
                run.status = "FAILED"
                raise
            finally:
                run.end_time = datetime.now(timezone.utc)
                self._write(run, source)

    def _write(self, run: Run, source: str) -> None:
        history_path = self.log_dir / f"loss_{run.run_name}_{run.run_id}.csv"
        if run.metric_history:
            with history_path.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["metric", "step", "value"])
                for key, values in run.metric_history.items():
                    w.writerows((key, s, v) for s, v in values)
            run.artifacts.append(str(history_path))
        new = not self.csv_path.exists()
        with self.csv_path.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            if new:
                w.writeheader()
            w.writerow({
                "run_id": run.run_id, "run_name": run.run_name, "experiment": run.experiment,
                "code_version": git_commit(), "source": source,
                "start_time": run.start_time.isoformat(timespec="seconds"),
                "end_time": run.end_time.isoformat(timespec="seconds"),
                "duration_s": round((run.end_time - run.start_time).total_seconds(), 3),
                "status": run.status,
                "params": json.dumps(run.params, default=str),
                "metrics": json.dumps({k: round(v, 6) for k, v in run.metrics.items()}),
                "artifacts": json.dumps(run.artifacts),
            })


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
