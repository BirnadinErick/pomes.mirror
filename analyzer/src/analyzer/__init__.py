import argparse
from pathlib import Path

import polars as pl


def convert_parquet(path: Path, output: Path = Path("logs.parquet")) -> None:
    schema = {
        "Timestamp(ms)": pl.Float64,
        "Current(uA)": pl.Float32,
        "D0-D7": pl.String,
    }

    (
        pl.scan_csv(path, schema_overrides=schema)
        .rename(
            {
                "Timestamp(ms)": "time_ms",
                "Current(uA)": "current_uA",
                "D0-D7": "bits_str",
            }
        )
        .with_columns(
            pl.col("bits_str").str.to_integer(base=2).cast(pl.UInt8).alias("bits")
        )
        .drop("bits_str")
        .sink_parquet(output, compression="zstd")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a PPK2 CSV log to Parquet.")
    parser.add_argument("csv_path", type=Path, help="path to the PPK2 CSV log file")
    args = parser.parse_args()

    if not args.csv_path.is_file():
        parser.error(f"file not found: {args.csv_path}")

    convert_parquet(args.csv_path)
    print(f"Wrote {Path('logs.parquet').resolve()}")


if __name__ == "__main__":
    main()
