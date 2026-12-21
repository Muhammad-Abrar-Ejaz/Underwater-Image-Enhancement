"""Checks for the optional partitioned MySQL result store."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from uie.database import mysql_results


def test_real_seed_data_is_split_for_partition_import() -> None:
    root = Path(__file__).resolve().parents[1] / "data" / "mysql_seed"
    expected = {"tune": 100, "test": 6320, "challenging": 480}
    for split, count in expected.items():
        with (root / f"{split}_metrics.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == count
        assert {row["split"] for row in rows} == {split}
        assert len({(r["run_name"], r["image_id"], r["method"]) for r in rows}) == count


def test_csv_result_mapping_and_split_validation() -> None:
    result = mysql_results.normalize_row(
        {
            "split": "challenging",
            "run_name": "run1",
            "image_id": "sample.png",
            "method": "proposed",
            "mse": "",
            "uiqm": "2.3",
            "uciqe": "nan",
        }
    )
    assert result["mse"] is None
    assert result["uiqm"] == 2.3
    assert result["uciqe"] is None
    with pytest.raises(ValueError, match="Unknown split"):
        mysql_results.normalize_row(
            {"split": "unknown", "run_name": "r", "image_id": "i", "method": "m"}
        )


def test_mysql_schema_defines_a_partition_for_every_split(monkeypatch: pytest.MonkeyPatch) -> None:
    statements: list[str] = []

    class Cursor:
        def execute(self, statement: str) -> None:
            statements.append(statement)

        def close(self) -> None:
            pass

    class Connection:
        def cursor(self) -> Cursor:
            return Cursor()

        def commit(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(mysql_results, "connect", lambda **kwargs: Connection())
    mysql_results.initialize()
    schema = statements[1]
    assert "PARTITION BY LIST COLUMNS (split)" in schema
    assert "PRIMARY KEY (split, run_name, image_id, method)" in schema
    for split, partition in mysql_results.PARTITIONS.items():
        assert f"PARTITION {partition} VALUES IN ('{split}')" in schema
