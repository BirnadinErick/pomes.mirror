import argparse
from pathlib import Path

import polars as pl


def convert_parquet(path: Path, out_dir: Path) -> Path:
    schema = {
        "Timestamp(ms)": pl.Float64,
        "Current(uA)": pl.Float32,
        "D0-D7": pl.String,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"{path.stem}.parquet"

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
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PPK2 CSV logs to Parquet.")
    parser.add_argument(
        "csv_paths", type=Path, nargs="+", help="one or more PPK2 CSV log files"
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=Path("parquets"),
        help="directory to write the Parquet files into (default: parquets/)",
    )
    args = parser.parse_args()

    for csv_path in args.csv_paths:
        if not csv_path.is_file():
            parser.error(f"file not found: {csv_path}")

    for csv_path in args.csv_paths:
        output = convert_parquet(csv_path, args.out_dir)
        print(f"Wrote {output.resolve()}")


if __name__ == "__main__":
    main()
