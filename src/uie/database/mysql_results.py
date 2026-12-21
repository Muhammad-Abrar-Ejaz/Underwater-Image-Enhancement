"""MySQL LIST partitioning for evaluation and live-demo measurements."""

from __future__ import annotations

import csv
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

SPLITS = ("tune", "test", "challenging", "demo")
NUMERIC_COLUMNS = (
    "mse",
    "psnr",
    "ssim",
    "uicm",
    "uism",
    "uiconm",
    "uiqm",
    "uciqe",
    "entropy",
    "avg_gradient",
    "time_ms",
    "mask_fraction",
)
COLUMNS = (
    "split",
    "run_name",
    "image_id",
    "method",
    *NUMERIC_COLUMNS,
    "region_count",
    "status",
    "error",
    "enhanced_path",
)
PARTITIONS = {"tune": "p_tune", "test": "p_test", "challenging": "p_challenging", "demo": "p_demo"}


def connection_settings() -> dict[str, Any]:
    """Read connection details from environment without storing a password in the project."""
    database = os.getenv("UIE_MYSQL_DATABASE", "uie_results")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", database):
        raise ValueError("UIE_MYSQL_DATABASE must contain only letters, digits, and underscores")
    port = int(os.getenv("UIE_MYSQL_PORT", "3306"))
    if not 1 <= port <= 65535:
        raise ValueError("UIE_MYSQL_PORT must be between 1 and 65535")
    return {
        "host": os.getenv("UIE_MYSQL_HOST", "127.0.0.1"),
        "port": port,
        "user": os.getenv("UIE_MYSQL_USER", "root"),
        "password": os.getenv("UIE_MYSQL_PASSWORD", ""),
        "database": database,
    }


def connect(*, with_database: bool = True) -> Any:
    """Open a MySQL connection; the connector is an optional project dependency."""
    try:
        import mysql.connector
    except ImportError as exc:
        raise RuntimeError(
            "Install MySQL support with: python -m pip install -e '.[mysql]'"
        ) from exc
    settings = connection_settings()
    if not with_database:
        settings.pop("database")
    try:
        return mysql.connector.connect(**settings)
    except mysql.connector.Error as exc:
        raise RuntimeError(f"Could not connect to MySQL: {exc}") from exc


def initialize() -> None:
    """Create one logical result table, physically partitioned by dataset split."""
    database = connection_settings()["database"]
    server = connect(with_database=False)
    try:
        cursor = server.cursor()
        try:
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{database}`")
        finally:
            cursor.close()
        server.commit()
    finally:
        server.close()

    db = connect()
    try:
        cursor = db.cursor()
        try:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS image_results (
                    split VARCHAR(20) NOT NULL,
                    run_name VARCHAR(128) NOT NULL,
                    image_id VARCHAR(255) NOT NULL,
                    method VARCHAR(64) NOT NULL,
                    mse DOUBLE NULL,
                    psnr DOUBLE NULL,
                    ssim DOUBLE NULL,
                    uicm DOUBLE NULL,
                    uism DOUBLE NULL,
                    uiconm DOUBLE NULL,
                    uiqm DOUBLE NULL,
                    uciqe DOUBLE NULL,
                    entropy DOUBLE NULL,
                    avg_gradient DOUBLE NULL,
                    time_ms DOUBLE NULL,
                    mask_fraction DOUBLE NULL,
                    region_count INT NULL,
                    status VARCHAR(16) NOT NULL DEFAULT 'ok',
                    error TEXT NULL,
                    enhanced_path TEXT NULL,
                    PRIMARY KEY (split, run_name, image_id, method)
                ) ENGINE=InnoDB
                PARTITION BY LIST COLUMNS (split) (
                    PARTITION p_tune VALUES IN ('tune'),
                    PARTITION p_test VALUES IN ('test'),
                    PARTITION p_challenging VALUES IN ('challenging'),
                    PARTITION p_demo VALUES IN ('demo')
                )
                """
            )
        finally:
            cursor.close()
        db.commit()
    finally:
        db.close()


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Map a CSV or demo result to the partitioned table's columns."""
    split = str(row.get("split", ""))
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    normalized = {column: row.get(column) for column in COLUMNS}
    for column in ("run_name", "image_id", "method"):
        if not normalized[column]:
            raise ValueError(f"Missing required result field: {column}")
    for column in NUMERIC_COLUMNS:
        normalized[column] = _number(normalized[column])
    normalized["region_count"] = (
        int(normalized["region_count"]) if normalized["region_count"] not in (None, "") else None
    )
    normalized["status"] = normalized["status"] or "ok"
    return normalized


def save_rows(rows: Iterable[dict[str, Any]]) -> int:
    """Insert or replace rows so re-importing a run does not create duplicates."""
    prepared = [normalize_row(row) for row in rows]
    if not prepared:
        return 0
    columns = ", ".join(f"`{column}`" for column in COLUMNS)
    placeholders = ", ".join(["%s"] * len(COLUMNS))
    db = connect()
    try:
        cursor = db.cursor()
        try:
            cursor.executemany(
                f"REPLACE INTO image_results ({columns}) VALUES ({placeholders})",
                [tuple(row[column] for column in COLUMNS) for row in prepared],
            )
            db.commit()
        finally:
            cursor.close()
    finally:
        db.close()
    return len(prepared)


def import_csv(path: str | Path) -> int:
    """Import one existing metrics_raw.csv file into the matching partitions."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return save_rows(csv.DictReader(stream))


def partition_counts() -> dict[str, int]:
    """Count rows in each physical partition for a clear live demonstration."""
    db = connect()
    try:
        cursor = db.cursor()
        try:
            result = {}
            for split, partition in PARTITIONS.items():
                cursor.execute(f"SELECT COUNT(*) FROM image_results PARTITION ({partition})")
                result[split] = int(cursor.fetchone()[0])
            return result
        finally:
            cursor.close()
    finally:
        db.close()


def explain_split(split: str) -> list[tuple[Any, ...]]:
    """Show which partition MySQL scans for a query on one split."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    db = connect()
    try:
        cursor = db.cursor()
        try:
            cursor.execute("EXPLAIN SELECT * FROM image_results WHERE split = %s", (split,))
            return list(cursor.fetchall())
        finally:
            cursor.close()
    finally:
        db.close()


def recent_rows(split: str, limit: int = 10) -> list[tuple[Any, ...]]:
    """Display stored measurements from one split, ordered by image and method."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    db = connect()
    try:
        cursor = db.cursor()
        try:
            cursor.execute(
                "SELECT run_name, image_id, method, uiqm, uciqe, psnr, "
                "region_count FROM image_results WHERE split = %s "
                "ORDER BY run_name DESC, image_id, method LIMIT %s",
                (split, limit),
            )
            return list(cursor.fetchall())
        finally:
            cursor.close()
    finally:
        db.close()
