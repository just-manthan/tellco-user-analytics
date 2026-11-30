"""A small, dependency-free, versioned feature store backed by SQLite.

Feature groups (e.g. ``user_engagement``) are saved as versioned tables with
metadata (entity key, description, feature list, row count, creation time)
so the same features can be reused on similar problems later::

    fs = FeatureStore("feature_store/features.db")
    fs.save("user_engagement", df, entity="MSISDN/Number", description="...")
    df = fs.load("user_engagement")              # latest version
    df = fs.load("user_engagement", version=1)   # specific version
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

_REGISTRY = "_feature_registry"


def _table(name: str, version: int) -> str:
    return f"fg_{name}_v{version}"


class FeatureStore:
    def __init__(self, path: str | Path = "feature_store/features.db"):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.execute(
            f"""CREATE TABLE IF NOT EXISTS {_REGISTRY} (
                name TEXT NOT NULL, version INTEGER NOT NULL, entity TEXT NOT NULL,
                description TEXT, features TEXT, n_rows INTEGER, created_at TEXT, tags TEXT,
                PRIMARY KEY (name, version))"""
        )
        self._conn.commit()

    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_name(name: str) -> None:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise ValueError("Feature group name must be alphanumeric/underscore and start with a letter")

    def latest_version(self, name: str) -> int | None:
        row = self._conn.execute(f"SELECT MAX(version) FROM {_REGISTRY} WHERE name = ?", (name,)).fetchone()
        return row[0]

    def save(self, name: str, df: pd.DataFrame, entity: str, description: str = "",
             tags: dict | None = None) -> int:
        """Store ``df`` as a new version of feature group ``name``; returns the version."""
        self._validate_name(name)
        if entity not in df.columns:
            raise KeyError(f"Entity column '{entity}' not in dataframe")
        if df[entity].duplicated().any():
            raise ValueError(f"Entity column '{entity}' must be unique per row")
        version = (self.latest_version(name) or 0) + 1
        df.to_sql(_table(name, version), self._conn, index=False, if_exists="fail")
        self._conn.execute(
            f"INSERT INTO {_REGISTRY} VALUES (?,?,?,?,?,?,?,?)",
            (name, version, entity, description,
             json.dumps([c for c in df.columns if c != entity]), len(df),
             datetime.now(timezone.utc).isoformat(timespec="seconds"), json.dumps(tags or {})),
        )
        self._conn.commit()
        return version

    def load(self, name: str, version: int | None = None, features: list[str] | None = None,
             entities: list | None = None) -> pd.DataFrame:
        """Load a feature group (latest version by default), optionally only
        some ``features`` and/or some ``entities``."""
        version = version or self.latest_version(name)
        if version is None:
            raise KeyError(f"Feature group '{name}' does not exist")
        meta = self.metadata(name, version)
        df = pd.read_sql(f'SELECT * FROM "{_table(name, version)}"', self._conn)
        if entities is not None:
            df = df[df[meta["entity"]].isin(entities)]
        if features is not None:
            unknown = set(features) - set(meta["features"])
            if unknown:
                raise KeyError(f"Unknown features: {sorted(unknown)}")
            df = df[[meta["entity"], *features]]
        return df.reset_index(drop=True)

    def metadata(self, name: str, version: int | None = None) -> dict:
        version = version or self.latest_version(name)
        row = self._conn.execute(f"SELECT * FROM {_REGISTRY} WHERE name = ? AND version = ?",
                                 (name, version)).fetchone()
        if row is None:
            raise KeyError(f"Feature group '{name}' v{version} does not exist")
        keys = ["name", "version", "entity", "description", "features", "n_rows", "created_at", "tags"]
        meta = dict(zip(keys, row, strict=True))
        meta["features"] = json.loads(meta["features"])
        meta["tags"] = json.loads(meta["tags"])
        return meta

    def list_groups(self) -> pd.DataFrame:
        return pd.read_sql(f"SELECT name, version, entity, n_rows, created_at, description "
                           f"FROM {_REGISTRY} ORDER BY name, version", self._conn)

    def delete(self, name: str, version: int) -> None:
        self._conn.execute(f'DROP TABLE IF EXISTS "{_table(name, version)}"')
        self._conn.execute(f"DELETE FROM {_REGISTRY} WHERE name = ? AND version = ?", (name, version))
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
