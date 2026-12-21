"""Manage and demonstrate MySQL partitioning of underwater image results."""

from __future__ import annotations

import argparse
from pathlib import Path

from uie.database import mysql_results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Create the database and partitioned results table")
    import_parser = commands.add_parser("import", help="Import one or more metrics_raw.csv files")
    import_parser.add_argument("csv", type=Path, nargs="+", help="Paths to metrics_raw.csv")
    commands.add_parser("counts", help="Show exact row counts in every physical partition")
    explain_parser = commands.add_parser("explain", help="Show partition pruning for a split")
    explain_parser.add_argument("split", choices=mysql_results.SPLITS)
    show_parser = commands.add_parser("show", help="Show stored results from one split")
    show_parser.add_argument("split", choices=mysql_results.SPLITS)
    show_parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args(argv)

    try:
        if args.command == "init":
            mysql_results.initialize()
            print("MySQL database and partitioned image_results table are ready.")
        elif args.command == "import":
            total = 0
            for path in args.csv:
                count = mysql_results.import_csv(path)
                total += count
                print(f"Imported {count} rows from {path}")
            print(f"Total rows imported: {total}")
        elif args.command == "counts":
            for split, count in mysql_results.partition_counts().items():
                print(f"{mysql_results.PARTITIONS[split]} ({split}): {count} rows")
        elif args.command == "explain":
            for row in mysql_results.explain_split(args.split):
                print(row)
        elif args.command == "show":
            print("run_name | image_id | method | UIQM | UCIQE | PSNR | regions")
            for row in mysql_results.recent_rows(args.split, args.limit):
                print(" | ".join(str(value) for value in row))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
