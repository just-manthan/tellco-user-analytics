"""Command-line interface: ``tellco run | synth | predict``."""

from __future__ import annotations

import argparse
import json
import logging
import sys

import pandas as pd

from . import __version__
from . import config as C


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tellco", description="TellCo user analytics toolkit")
    p.add_argument("--version", action="version", version=f"tellco {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the full analysis pipeline")
    run.add_argument("--data", help="path to telcom_data.xlsx/.csv/.parquet")
    run.add_argument("--synthetic", action="store_true", help="use generated demo data")
    run.add_argument("--n-synthetic", type=int, default=20_000)
    run.add_argument("--artifacts", default=str(C.DEFAULT_ARTIFACT_DIR))
    run.add_argument("--feature-store", default=str(C.DEFAULT_FEATURE_STORE))
    run.add_argument("--db-url", help="SQLite path or SQLAlchemy URL for the final score table")
    run.add_argument("--no-mlflow", action="store_true", help="log runs to CSV only")

    syn = sub.add_parser("synth", help="write a synthetic xDR file with the TellCo schema")
    syn.add_argument("output")
    syn.add_argument("--sessions", type=int, default=20_000)
    syn.add_argument("--users", type=int, default=6_000)

    pred = sub.add_parser("predict", help="predict satisfaction for a CSV of user metrics")
    pred.add_argument("input")
    pred.add_argument("--model", default=str(C.DEFAULT_ARTIFACT_DIR / "models" / "satisfaction_model.joblib"))
    pred.add_argument("--output", default="-")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.command == "run":
        from .pipeline import run_pipeline
        if not args.data and not args.synthetic:
            if C.DEFAULT_RAW_DATA.exists():
                args.data = str(C.DEFAULT_RAW_DATA)
            else:
                logging.warning("No --data given and %s not found: using synthetic data", C.DEFAULT_RAW_DATA)
                args.synthetic = True
        summary = run_pipeline(args.data, synthetic=args.synthetic, artifact_dir=args.artifacts,
                               feature_store_path=args.feature_store, db_url=args.db_url,
                               use_mlflow=not args.no_mlflow, n_synthetic=args.n_synthetic)
        print(json.dumps({k: summary[k] for k in ("data_source", "n_users", "best_model", "runtime_s")}, indent=2))
    elif args.command == "synth":
        from .data import save_synthetic
        path = save_synthetic(args.output, n_sessions=args.sessions, n_users=args.users)
        print(f"wrote {path}")
    elif args.command == "predict":
        from .satisfaction import load_model, predict
        bundle = load_model(args.model)
        df = pd.read_csv(args.input)
        df["predicted_satisfaction"] = predict(bundle, df)
        df.to_csv(sys.stdout if args.output == "-" else args.output, index=False)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
