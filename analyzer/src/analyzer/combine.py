"""Combine several PPK2 capture logs into a single statistics table.

Each CSV in the input directory is a separate capture that only contains some
of the models. This script converts every CSV in the directory to Parquet (reusing
``analyzer.convert``), splits each log into contiguous model events (reusing
``analyzer.stats``), pools all events together, and writes one per-pattern
statistics table back into the input directory.

Plot generation is intentionally not part of this step.
"""

import argparse
from pathlib import Path

import polars as pl

from analyzer import ensure_utf8_stdio
from analyzer.convert import convert_parquet
from analyzer.stats import (
    DEFAULT_SUPPLY_V,
    build_events,
    compare_variants,
    per_pattern_stats,
    summary_table,
)


def gather_csvs(dir_path: Path, exclude: Path | None = None) -> list[Path]:
    """All CSV logs directly inside ``dir_path`` (sorted by name), optionally
    excluding one path (used to skip the output table on re-runs)."""
    exc = exclude.resolve() if exclude else None
    return sorted(
        p
        for p in dir_path.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".csv"
        and (exc is None or p.resolve() != exc)
    )


def combine_events(
    dir_path: Path,
    parquet_dir: Path,
    dt_ms: float,
    min_samples: int,
    supply_v: float,
    out_csv: Path | None = None,
    force: bool = False,
) -> tuple[pl.DataFrame, list[Path]]:
    """Convert each CSV to Parquet, build per-log events, and pool them.

    If a Parquet file with the same stem already exists in ``parquet_dir``, it
    is reused instead of re-converting, unless ``force`` is set.

    Returns the concatenated event frame and the list of input CSVs used.
    """
    csvs = gather_csvs(dir_path, exclude=out_csv)
    if not csvs:
        raise SystemExit(f"no .csv logs found in {dir_path}")

    frames: list[pl.DataFrame] = []
    for csv in csvs:
        parquet = parquet_dir / f"{csv.stem}.parquet"
        if parquet.is_file() and not force:
            print(f"Reusing {parquet}")
        else:
            parquet = convert_parquet(csv, parquet_dir)
            print(f"Wrote {parquet}")
        events = build_events(parquet, dt_ms, min_samples, supply_v)
        if events.height:
            frames.append(events)

    if not frames:
        raise SystemExit("no events found in any of the logs")
    # All per-log event frames share the same schema, so a vertical concat
    # pools every model/variant across captures into one table.
    return pl.concat(frames, how="vertical"), csvs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine PPK2 logs in a directory into one statistics table."
    )
    parser.add_argument(
        "dir_path",
        type=Path,
        help="directory containing the PPK2 CSV logs to combine",
    )
    parser.add_argument(
        "--sample-period-ms",
        type=float,
        default=0.01,
        help="sample period in ms (default 0.01 = 100 kHz)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=1,
        help="drop events shorter than this many samples (default 1)",
    )
    parser.add_argument(
        "--voltage",
        type=float,
        default=DEFAULT_SUPPLY_V,
        help=f"constant supply voltage in V (default {DEFAULT_SUPPLY_V})",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=3,
        help="decimal places in the printed table (default 3)",
    )
    parser.add_argument(
        "--parquet-dir",
        type=Path,
        default=Path("parquets"),
        help="directory to write the Parquet files into (default: parquets/)",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="where to write the combined table (default: <dir_path>/stats-combined.csv)",
    )
    parser.add_argument(
        "-F",
        "--force",
        action="store_true",
        help="re-convert CSVs to Parquet even if a Parquet file already exists",
    )
    args = parser.parse_args()

    ensure_utf8_stdio()

    if not args.dir_path.is_dir():
        parser.error(f"not a directory: {args.dir_path}")

    out_csv = args.out_csv or (args.dir_path / "stats-combined.csv")

    events, csvs = combine_events(
        args.dir_path,
        args.parquet_dir,
        args.sample_period_ms,
        args.min_samples,
        args.voltage,
        out_csv=out_csv,
        force=args.force,
    )
    stats = per_pattern_stats(events, args.voltage)  # micro units

    with pl.Config(
        tbl_cols=-1,
        tbl_rows=-1,
        tbl_width_chars=250,
        float_precision=args.decimals,
        fmt_str_lengths=50,
    ):
        print(
            f"\nCombined {len(csvs)} log(s); {events.height} events total (V = {args.voltage} V)"
        )
        print("Values are mean ± std across events; units in milli.\n")
        print(summary_table(stats, args.decimals))
        print("\nOptimized vs baseline (% change):\n")
        print(compare_variants(stats))

    stats.write_csv(out_csv)
    print(f"\nWrote {out_csv.resolve()}")


if __name__ == "__main__":
    main()
