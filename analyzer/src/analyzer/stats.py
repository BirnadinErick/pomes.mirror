import argparse
from pathlib import Path

import polars as pl

# From the Rust toggle_model(): d0 is the MSB, d7 the LSB.
# These are the decimal values of the bit patterns in the comments.
PATTERNS = [
    (0b0011_1110, "LDA", "baseline"),
    (0b0011_1111, "LDA", "optimized"),
    (0b0101_1110, "XGBoost", "baseline"),
    (0b0101_1111, "XGBoost", "optimized"),
    (0b0110_1110, "RandomForest", "baseline"),
    (0b0110_1111, "RandomForest", "optimized"),
    (0b0111_0110, "SVM", "baseline"),
    (0b0111_0111, "SVM", "optimized"),
    (0b0111_1010, "NN", "baseline"),
    (0b0111_1011, "NN", "optimized"),
    (0b1111_1111, "idle", "-"),  # all pins high, as at the start of your log
]

LABELS = pl.DataFrame(
    {
        "pattern": [p for p, _, _ in PATTERNS],
        "model": [m for _, m, _ in PATTERNS],
        "variant": [v for _, _, v in PATTERNS],
    },
    schema={"pattern": pl.UInt8, "model": pl.String, "variant": pl.String},
)


def build_events(path: Path, dt_ms: float, min_samples: int) -> pl.DataFrame:
    """Split the log into contiguous runs of the same bit pattern."""
    events = (
        pl.scan_parquet(path)
        .with_columns(pl.col("bits").rle_id().alias("seg"))
        .group_by("seg", maintain_order=True)
        .agg(
            pl.col("bits").first().alias("pattern"),
            pl.col("time_ms").first().alias("t_start_ms"),
            pl.len().alias("n_samples"),
            pl.col("current_uA").mean().alias("mean_uA"),
            pl.col("current_uA").max().alias("peak_uA"),
            pl.col("current_uA").sum().cast(pl.Float64).alias("sum_uA"),
        )
        .collect(engine="streaming")
        .sort("seg")
    )

    # The first and last events are cut off by the start/stop of the capture.
    events = events.filter(
        (pl.col("seg") > pl.col("seg").min()) & (pl.col("seg") < pl.col("seg").max())
    )

    # Drop glitches (e.g. pins changing a few samples apart).
    events = events.filter(pl.col("n_samples") >= min_samples)

    return (
        events.with_columns(
            (pl.col("n_samples") * dt_ms).alias("duration_ms"),
            # uA * ms = nC, so /1000 gives uC
            (pl.col("sum_uA") * dt_ms / 1000).alias("charge_uC"),
        )
        .join(LABELS, on="pattern", how="left")
        .with_columns(
            pl.col("model").fill_null("unknown"),
            pl.col("variant").fill_null("-"),
        )
    )


def per_pattern_stats(events: pl.DataFrame) -> pl.DataFrame:
    return (
        events.group_by("pattern", "model", "variant")
        .agg(
            pl.len().alias("events"),
            pl.col("duration_ms").mean().alias("avg_runtime_ms"),
            pl.col("duration_ms").std().alias("std_runtime_ms"),
            # sample-weighted: total current sum / total samples
            (pl.col("sum_uA").sum() / pl.col("n_samples").sum()).alias(
                "avg_current_uA"
            ),
            pl.col("peak_uA").max().alias("max_peak_uA"),
            pl.col("charge_uC").mean().alias("avg_charge_uC"),
            pl.col("charge_uC").sum().alias("total_charge_uC"),
        )
        .with_columns(
            pl.col("pattern")
            .map_elements(lambda b: format(b, "08b"), return_dtype=pl.String)
            .alias("bits")
        )
        .select(
            "model",
            "variant",
            "bits",
            "pattern",
            "events",
            "avg_runtime_ms",
            "std_runtime_ms",
            "avg_current_uA",
            "max_peak_uA",
            "avg_charge_uC",
            "total_charge_uC",
        )
        .sort("model", "variant")
    )


def compare_variants(stats: pl.DataFrame) -> pl.DataFrame:
    base = stats.filter(pl.col("variant") == "baseline")
    opt = stats.filter(pl.col("variant") == "optimized")
    cols = ["avg_runtime_ms", "avg_current_uA", "avg_charge_uC"]
    joined = base.select("model", *cols).join(
        opt.select("model", *cols), on="model", suffix="_opt"
    )
    return joined.select(
        "model",
        *[
            ((pl.col(f"{c}_opt") / pl.col(c) - 1) * 100).alias(f"{c}_change_%")
            for c in cols
        ],
    ).sort("model")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-event statistics from a PPK2 Parquet log."
    )
    parser.add_argument(
        "parquet_path", type=Path, help="Parquet file from the converter"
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
        default=3,
        help="drop events shorter than this many samples (default 3)",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="optional: write the per-pattern table to this CSV",
    )
    args = parser.parse_args()

    if not args.parquet_path.is_file():
        parser.error(f"file not found: {args.parquet_path}")

    events = build_events(args.parquet_path, args.sample_period_ms, args.min_samples)
    stats = per_pattern_stats(events)

    with pl.Config(tbl_cols=-1, tbl_rows=-1, tbl_width_chars=200, float_precision=3):
        print(f"\n{events.height} events analysed\n")
        print(stats)
        print("\nOptimized vs baseline (% change):\n")
        print(compare_variants(stats))

        unknown = stats.filter(pl.col("model") == "unknown")
        if unknown.height:
            print(
                "\nWarning: patterns not in the Rust mapping (glitches or wrong bit order?):"
            )
            print(unknown.select("bits", "pattern", "events", "avg_runtime_ms"))

    if args.out_csv:
        stats.write_csv(args.out_csv)
        print(f"\nWrote {args.out_csv.resolve()}")


if __name__ == "__main__":
    main()
