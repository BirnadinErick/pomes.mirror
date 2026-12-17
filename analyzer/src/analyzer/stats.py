import argparse
from pathlib import Path

import polars as pl

from analyzer import ensure_utf8_stdio

DEFAULT_SUPPLY_V = 5.0  # constant supply voltage used for power / energy
IDLE = 0b1111_1111

PATTERNS = [
    #
    # ESP32 Models
    #
    (0x21, "LDA", "baseline"),
    (0x31, "LDA", "optimized"),
    (0x22, "XGBoost", "baseline"),
    (0x32, "XGBoost", "optimized"),
    (0x23, "RandomForest", "baseline"),
    (0x33, "RandomForest", "optimized"),
    (0x24, "SVM", "baseline"),
    (0x34, "SVM", "optimized"),
    (0x25, "NN", "baseline"),
    (0x35, "NN", "optimized"),
    (0x26, "1DCNN", "baseline"),
    (0x36, "1DCNN", "optimized"),
    (0x27, "2DCNN", "STFT"),
    (0x28, "2DCNN", "CWT"),
    (0x29, "2DCNN", "DS-STFT"),
    (0x2A, "2DCNN", "DS-CWT"),
    (0xA6, "1DCNN", "Quantized"),
    (0xA7, "1DCNN", "Raw Quantized"),
    (0xA8, "2DCNN", "STFT33 Quantized"),
    (0xA9, "2DCNN", "CWT125 Quantized"),
    (0xAA, "2DCNN", "DSSTFT Quantized"),
    (0xAB, "2DCNN", "DSCWT Quantized"),
    (0xAC, "2DCNN", "VGGSTFT Quantized"),
    (0xAD, "2DCNN", "VGGCWT Quantized"),
    #
    # AKIDA Models
    #
    (0x48, "2DCNN-AKD", "STFT"),
    (0x49, "2DCNN-AKD", "CWT"),
    (0x4A, "2DCNN-AKD", "KWS-STFT"),
    (0x4B, "2DCNN-AKD", "KWS-CWT"),
    (0x4C, "2DCNN-AKD", "VGG-STFT"),
    (0x4D, "2DCNN-AKD", "VGG-CWT"),
    #
    # AKIDA Models - FTSF
    #
    (0x58, "2DCNN-AKD-FTSF", "STFT"),
    (0x59, "2DCNN-AKD-FTSF", "CWT"),
    (0x5A, "2DCNN-AKD-FTSF", "KWS-STFT"),
    (0x5B, "2DCNN-AKD-FTSF", "KWS-CWT"),
    (0x5C, "2DCNN-AKD-FTSF", "VGG-STFT"),
    (0x5D, "2DCNN-AKD-FTSF", "VGG-CWT"),
    #
    # FTSF Models
    #
    (0x71, "LDA-FTSF", "baseline"),
    (0x81, "LDA-FTSF", "optimized"),
    (0x72, "XGBoost-FTSF", "baseline"),
    (0x82, "XGBoost-FTSF", "optimized"),
    (0x73, "RandomForest-FTSF", "baseline"),
    (0x83, "RandomForest-FTSF", "optimized"),
    (0x74, "SVM-FTSF", "baseline"),
    (0x84, "SVM-FTSF", "optimized"),
    (0x75, "NN-FTSF", "baseline"),
    (0x85, "NN-FTSF", "optimized"),
    (0x96, "1DCNN-FTSF", "baseline"),
    (0x97, "1DCNN-FTSF", "optimized"),
    (0x98, "2DCNN-FTSF", "STFT"),
    (0x99, "2DCNN-FTSF", "CWT"),
    (0x9A, "2DCNN-FTSF", "DS-STFT"),
    (0x9B, "2DCNN-FTSF", "DS-CWT"),
    # FTSF Quantized
    (0xC6, "1DCNN-FTSF", "Quantized"),
    (0xC7, "1DCNN-FTSF", "Optimized Quantized"),
    (0xC8, "2DCNN-FTSF", "STFT33 Quantized"),
    (0xC9, "2DCNN-FTSF", "CWT125 Quantized"),
    (0xCA, "2DCNN-FTSF", "DSSTFT Quantized"),
    (0xCB, "2DCNN-FTSF", "DSCWT Quantized"),
    (0xCC, "2DCNN-FTSF", "VGGSTFT Quantized"),
    (0xCD, "2DCNN-FTSF", "VGGCWT Quantized"),
    (0xCE, "1DCNN-FTSF", "Raw Quantized"),
]
KNOWN = [p for p, _, _ in PATTERNS]

LABELS = pl.DataFrame(
    {
        "pattern": [IDLE] + KNOWN,
        "model": ["IDLE"] + [m for _, m, _ in PATTERNS],
        "variant": ["-"] + [v for _, _, v in PATTERNS],
    },
    schema={"pattern": pl.UInt8, "model": pl.String, "variant": pl.String},
)

# All internal computation is in micro units (uA, uC, uW, uJ) and ms.
# Unit algebra: uA * V = uW, uC * V = uJ, uA * ms = nC (-> /1000 = uC).
MICRO_SUFFIXES = ("_uA", "_uC", "_uW", "_uJ")


def to_milli(df: pl.DataFrame) -> pl.DataFrame:
    """Convert every *_uX column to *_mX (divide by 1000), keeping column order."""
    return df.select(
        [
            (pl.col(c) / 1000).alias(f"{c[:-2]}m{c[-1]}")
            if c.endswith(MICRO_SUFFIXES)
            else pl.col(c)
            for c in df.columns
        ]
    )


def build_events(
    path: Path, dt_ms: float, min_samples: int, supply_v: float
) -> pl.DataFrame:
    """Split the log into contiguous runs of the same (mapped) bit pattern.

    Returns events tagged with the log's file name (``log``) so that
    :func:`per_pattern_stats` can drop the first and last event per log
    (they are cut off by the start/stop of the capture) before pooling.
    """
    log_name = path.stem
    events = (
        pl.scan_parquet(path)
        # Any pattern not in the table becomes IDLE, per sample.
        .with_columns(
            pl.when(pl.col("bits").is_in(KNOWN))
            .then(pl.col("bits"))
            .otherwise(pl.lit(IDLE, dtype=pl.UInt8))
            .alias("bits"),
            pl.lit(log_name).alias("log"),
        )
        .with_columns(pl.col("bits").rle_id().alias("seg"))
        .group_by("seg", "log", maintain_order=True)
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

    # The first and last events of each log are cut off by the start/stop
    # of the capture; drop them per log.
    events = events.filter(
        (pl.col("seg") > pl.col("seg").min().over("log"))
        & (pl.col("seg") < pl.col("seg").max().over("log"))
    )

    # Drop very short events (transition glitches between two model patterns).
    events = events.filter(pl.col("n_samples") >= min_samples)

    return (
        events.with_columns(
            (pl.col("n_samples") * dt_ms).alias("duration_ms"),
            # uA * ms = nC, so /1000 gives uC
            (pl.col("sum_uA") * dt_ms / 1000).alias("charge_uC"),
            (pl.col("mean_uA") / pl.col("peak_uA")).alias("avg_peak_ratio"),
        )
        .with_columns(
            # uA * V = uW
            (pl.col("mean_uA") * supply_v).alias("power_uW"),
            (pl.col("peak_uA") * supply_v).alias("peak_power_uW"),
            # uC * V = uJ
            (pl.col("charge_uC") * supply_v).alias("energy_uJ"),
        )
        .join(LABELS, on="pattern", how="left")
    )


def per_pattern_stats(events: pl.DataFrame, supply_v: float) -> pl.DataFrame:
    """Per-pattern statistics in micro units (uA, uC, uW, uJ) and ms.

    "avg_*" = mean, "std_*" = sample standard deviation across events
    (null when a pattern has only one event).
    """
    return (
        events.group_by("pattern", "model", "variant")
        .agg(
            pl.len().alias("events"),
            pl.col("n_samples").sum().alias("samples"),
            pl.col("duration_ms").mean().alias("avg_runtime_ms"),
            pl.col("duration_ms").std().alias("std_runtime_ms"),
            # sample-weighted: total current sum / total samples
            (pl.col("sum_uA").sum() / pl.col("n_samples").sum()).alias(
                "avg_current_uA"
            ),
            # spread of the per-event mean current across events
            pl.col("mean_uA").std().alias("std_current_uA"),
            pl.col("peak_uA").mean().alias("avg_peak_uA"),
            pl.col("peak_uA").std().alias("std_peak_uA"),
            pl.col("peak_uA").max().alias("max_peak_uA"),
            pl.col("avg_peak_ratio").mean().alias("avg_peak_ratio"),
            pl.col("avg_peak_ratio").std().alias("std_peak_ratio"),
            pl.col("power_uW").std().alias("std_power_uW"),
            pl.col("peak_power_uW").max().alias("max_peak_power_uW"),
            pl.col("charge_uC").mean().alias("avg_charge_uC"),
            pl.col("charge_uC").std().alias("std_charge_uC"),
            pl.col("charge_uC").sum().alias("total_charge_uC"),
            pl.col("energy_uJ").mean().alias("avg_energy_uJ"),
            pl.col("energy_uJ").std().alias("std_energy_uJ"),
            pl.col("energy_uJ").sum().alias("total_energy_uJ"),
        )
        .with_columns(
            # sample-weighted average power = avg current * V
            (pl.col("avg_current_uA") * supply_v).alias("avg_power_uW"),
            pl.when(pl.col("model") == "IDLE")
            .then(pl.lit("all others"))
            .otherwise(
                pl.col("pattern").map_elements(
                    lambda b: format(b, "08b"), return_dtype=pl.String
                )
            )
            .alias("bits"),
        )
        .sort("model", "variant")
    )


def _pm(mean: float | None, std: float | None, d: int) -> str:
    """Format 'mean ± std' with d decimals (std omitted if undefined)."""
    if mean is None:
        return "n/a"
    if std is None or std != std:  # None or NaN  # noqa: PLR0124
        return f"{mean:.{d}f}"
    return f"{mean:.{d}f} ± {std:.{d}f}"


def summary_table(stats_micro: pl.DataFrame, decimals: int = 3) -> pl.DataFrame:
    """Per-model table (IDLE excluded) in milli units, values as 'mean ± std'."""
    d = decimals
    m = to_milli(stats_micro.filter(pl.col("model") != "IDLE"))
    # print(m.columns)
    rows = []
    for r in m.iter_rows(named=True):
        rows.append(
            {
                "model": r["model"],
                "variant": r["variant"],
                "events": r["events"],
                "samples": r["samples"],
                "runtime [ms]": _pm(r["avg_runtime_ms"], r["std_runtime_ms"], d),
                "avg current [mA]": _pm(r["avg_current_mA"], r["std_current_mA"], d),
                "avg power [mW]": _pm(r["avg_power_mW"], r["std_power_mW"], d),
                "avg energy [mJ]": _pm(r["avg_energy_mJ"], r["std_energy_mJ"], d),
                "peak current [mA]": _pm(r["avg_peak_mA"], r["std_peak_mA"], d),
                "max peak [mA]": _pm(r["max_peak_mA"], None, d),
                "avg:peak": _pm(r["avg_peak_ratio"], r["std_peak_ratio"], d),
            }
        )
    return pl.DataFrame(rows)


def compare_variants(stats: pl.DataFrame) -> pl.DataFrame:
    base = stats.filter(pl.col("variant") == "baseline")
    opt = stats.filter(pl.col("variant") == "optimized")
    cols = [
        "avg_runtime_ms",
        "avg_current_uA",
        "avg_power_uW",
        "avg_charge_uC",
        "avg_energy_uJ",
    ]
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
        default=1,
        help="drop events shorter than this many samples (default 3)",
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
        "--out-csv",
        type=Path,
        default=None,
        help="optional: write the full per-pattern table (micro units) to this CSV",
    )
    args = parser.parse_args()

    ensure_utf8_stdio()

    if not args.parquet_path.is_file():
        parser.error(f"file not found: {args.parquet_path}")

    events = build_events(
        args.parquet_path, args.sample_period_ms, args.min_samples, args.voltage
    )
    stats = per_pattern_stats(events, args.voltage)  # micro units

    with pl.Config(
        tbl_cols=-1,
        tbl_rows=-1,
        tbl_width_chars=250,
        float_precision=args.decimals,
        fmt_str_lengths=50,
    ):
        print(f"\n{events.height} events analysed (V = {args.voltage} V)")
        print("Values are mean ± std across events; units in milli.\n")
        print(summary_table(stats, args.decimals))
        print("\nOptimized vs baseline (% change):\n")
        print(compare_variants(stats))

    if args.out_csv:
        stats.write_csv(args.out_csv)
        print(f"\nWrote {args.out_csv.resolve()}")


if __name__ == "__main__":
    main()
