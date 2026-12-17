import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("pgf")
# Configure Matplotlib to use standard LaTeX formatting for PGF exports
mpl.rcParams.update(
    {
        "pgf.texsystem": "pdflatex",
        "font.family": "serif",
        "text.usetex": True,
        "pgf.rcfonts": False,  # Prevents inserting Matplotlib-specific font macros like \mathdefault
    }
)

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# ---------------------------------------------------------------------------
# 1. Group styling (color + symbol)
# ---------------------------------------------------------------------------
GROUP_STYLE = {
    "Classical ML (ESP32)": {"color": "#1f77b4", "marker": "o"},
    "Tiny MLP (ESP32)": {"color": "#9467bd", "marker": "D"},
    "1D CNN (ESP32)": {"color": "#ff7f0e", "marker": "s"},
    "2D CNN (FP32)": {"color": "#d62728", "marker": "^"},
    "2D CNN (Quantized)": {"color": "#8c564b", "marker": "v"},
    "2D CNN (Akida AKD1500)": {"color": "#2ca02c", "marker": "P"},
}
GROUP_ORDER = list(GROUP_STYLE.keys())
GROUP_ORD_MAP = {g: i for i, g in enumerate(GROUP_ORDER)}

# Map (model, variant) in stats-combined.csv -> (Platform, Model, Regime) in benchmark_all_models.csv
ACC_LOOKUP = {
    ("1DCNN", "baseline"): ("ESP32 / CPU", "1D CNN", "Baseline"),
    ("1DCNN", "optimized"): ("ESP32 / CPU", "1D CNN", "Optimized"),
    ("1DCNN", "Quantized"): ("ESP32 / CPU", "1D CNN [INT8]", "Optimized"),
    ("1DCNN", "Raw Quantized"): ("ESP32 / CPU", "1D CNN (Raw) [INT8]", "Raw 51.2kHz"),
    ("2DCNN", "STFT"): ("ESP32 / CPU", "2D CNN (STFT)", "2D Spectrogram"),
    ("2DCNN", "STFT33 Quantized"): (
        "ESP32 / CPU",
        "2D CNN (STFT) [INT8]",
        "2D Spectrogram",
    ),
    ("2DCNN", "CWT"): ("ESP32 / CPU", "2D CNN (CWT)", "2D Scalogram"),
    ("2DCNN", "CWT125 Quantized"): (
        "ESP32 / CPU",
        "2D CNN (CWT) [INT8]",
        "2D Scalogram",
    ),
    ("LDA", "baseline"): ("ESP32 / CPU", "LDA", "Baseline"),
    ("LDA", "optimized"): ("ESP32 / CPU", "LDA", "Optimized"),
    ("NN", "baseline"): ("ESP32 / CPU", "Tiny MLP", "Baseline"),
    ("NN", "optimized"): ("ESP32 / CPU", "Tiny MLP", "Optimized"),
    ("RandomForest", "baseline"): ("ESP32 / CPU", "Random Forest", "Baseline"),
    ("RandomForest", "optimized"): ("ESP32 / CPU", "Random Forest", "Optimized"),
    ("SVM", "baseline"): ("ESP32 / CPU", "SVM", "Baseline"),
    ("SVM", "optimized"): ("ESP32 / CPU", "SVM", "Optimized"),
    ("XGBoost", "baseline"): ("ESP32 / CPU", "XGBoost", "Baseline"),
    ("XGBoost", "optimized"): ("ESP32 / CPU", "XGBoost", "Optimized"),
    ("2DCNN-AKD", "STFT"): ("Akida AKD1500", "2D CNN (STFT)", "Akida v1 (4-bit)"),
    ("2DCNN-AKD", "CWT"): ("Akida AKD1500", "2D CNN (CWT)", "Akida v1 (4-bit)"),
    ("2DCNN-AKD", "KWS-STFT"): (
        "Akida AKD1500",
        "DS-CNN KWS (STFT)",
        "Akida v1 (4-bit)",
    ),
    ("2DCNN-AKD", "KWS-CWT"): ("Akida AKD1500", "DS-CNN KWS (CWT)", "Akida v1 (4-bit)"),
    ("2DCNN-AKD", "VGG-STFT"): ("Akida AKD1500", "VGG UTK (STFT)", "Akida v1 (4-bit)"),
    ("2DCNN-AKD", "VGG-CWT"): ("Akida AKD1500", "VGG UTK (CWT)", "Akida v1 (4-bit)"),
}


def load_data(stats_path: Path, bench_path: Path) -> tuple[pl.DataFrame, dict]:
    stats = pl.read_csv(stats_path)
    stats = stats.rename({c: c.strip() for c in stats.columns})

    # Read semicolon-delimited CSV with comma decimals
    bench = pl.read_csv(bench_path, separator=";")
    bench = bench.rename({c: c.strip() for c in bench.columns})

    # Extract IDLE reference row
    idle_df = stats.filter(pl.col("model") == "IDLE")
    idle_row = idle_df.row(0, named=True) if idle_df.height > 0 else {}

    models_df = stats.filter(pl.col("model") != "IDLE")

    # Filter benchmark file to DC Motor (51.2 kHz) and parse decimal-comma Accuracy (%)
    bench_dc = bench.filter(
        pl.col("Dataset").str.contains("DC Motor", literal=True)
    ).with_columns(
        pl.col("Accuracy (%)")
        .cast(pl.Utf8)
        .str.replace_all(",", ".")
        .cast(pl.Float64, strict=False)
        .alias("accuracy_pct")
    )

    # Build a mapping DataFrame for joining accuracy cleanly in Polars
    lookup_rows = [
        {"model": m, "variant": v, "Platform": plat, "Model": mdl, "Regime": reg}
        for (m, v), (plat, mdl, reg) in ACC_LOOKUP.items()
    ]
    lookup_df = (
        pl.DataFrame(lookup_rows)
        .join(
            bench_dc.select(["Platform", "Model", "Regime", "accuracy_pct"]),
            on=["Platform", "Model", "Regime"],
            how="left",
        )
        .select(["model", "variant", "accuracy_pct"])
    )

    models_df = (
        models_df.join(lookup_df, on=["model", "variant"], how="left")
        .with_columns(
            # Derived metrics (convenient units)
            (pl.col("avg_current_uA") / 1000.0).alias("avg_current_mA"),
            (pl.col("std_current_uA") / 1000.0).alias("std_current_mA"),
            (pl.col("avg_peak_uA") / 1000.0).alias("avg_peak_mA"),
            (pl.col("avg_power_uW") / 1000.0).alias("avg_power_mW"),
            (pl.col("std_power_uW") / 1000.0).alias("std_power_mW"),
            # CSV's avg_peak_ratio is avg_current / avg_peak; invert for Peak / Avg
            (pl.col("avg_peak_uA") / pl.col("avg_current_uA")).alias(
                "peak_to_avg_ratio"
            ),
            # Group assignment
            pl.when(pl.col("model") == "2DCNN-AKD")
            .then(pl.lit("2D CNN (Akida AKD1500)"))
            .when(
                (pl.col("model") == "2DCNN")
                & pl.col("variant").str.contains("Quantized")
            )
            .then(pl.lit("2D CNN (Quantized)"))
            .when(pl.col("model") == "2DCNN")
            .then(pl.lit("2D CNN (FP32)"))
            .when(pl.col("model") == "1DCNN")
            .then(pl.lit("1D CNN (ESP32)"))
            .when(pl.col("model") == "NN")
            .then(pl.lit("Tiny MLP (ESP32)"))
            .otherwise(pl.lit("Classical ML (ESP32)"))
            .alias("group"),
        )
        .with_columns(
            pl.col("group").replace_strict(GROUP_ORD_MAP, default=99).alias("group_ord")
        )
        .sort(["group_ord", "model", "variant"])
        .with_row_index(name="id", offset=1)
        .with_columns(
            pl.format(
                "{}: {} ({})", pl.col("id"), pl.col("model"), pl.col("variant")
            ).alias("short_label")
        )
    )

    return models_df, idle_row


# ---------------------------------------------------------------------------
# 2. Helpers: bottom legend & dual PNG/PGF save
# ---------------------------------------------------------------------------
def add_bottom_legend(
    fig, df: pl.DataFrame, include_group_key: bool = True, extra_note: str = ""
):
    present_groups = set(df["group"].to_list())
    if include_group_key:
        handles = [
            mlines.Line2D(
                [],
                [],
                color=GROUP_STYLE[g]["color"],
                marker=GROUP_STYLE[g]["marker"],
                linestyle="None",
                markersize=7,
                label=g,
            )
            for g in GROUP_ORDER
            if g in present_groups
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=3,
            frameon=False,
            fontsize=8.0,
            bbox_to_anchor=(0.5, 0.145),
        )

    entries = df["short_label"].to_list()
    ncols = 4
    nrows = int(np.ceil(len(entries) / ncols))
    lines = []
    for r in range(nrows):
        row_items = []
        for c in range(ncols):
            idx = c * nrows + r
            if idx < len(entries):
                row_items.append(f"{entries[idx]:<30}")
        lines.append("".join(row_items).rstrip())
    caption = "\n".join(lines)
    if extra_note:
        caption = f"{extra_note}\n{caption}"

    fig.text(
        0.5,
        0.01,
        caption,
        ha="center",
        va="bottom",
        fontsize=6.5,
        family="monospace",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#f7f7f7",
            "edgecolor": "#cccccc",
        },
    )


def save_both(fig, out_dir: Path, stem: str, dpi: int):
    for ext in (".png", ".pgf"):
        path = out_dir / f"{stem}{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"wrote {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Plotting functions
# ---------------------------------------------------------------------------
def plot_metric(
    models_df: pl.DataFrame,
    out_dir: Path,
    dpi: int,
    y_col: str,
    yerr_col: str | None,
    ylabel: str,
    title: str,
    stem: str,
    log_y: bool = False,
    ref_val: float | None = None,
    ref_label: str = "",
):
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    for g in GROUP_ORDER:
        sub = models_df.filter(pl.col("group") == g)
        if sub.height == 0:
            continue
        st = GROUP_STYLE[g]
        xs = sub["id"].to_numpy()
        ys = sub[y_col].to_numpy()
        if yerr_col and yerr_col in sub.columns:
            yerr = sub[yerr_col].to_numpy()
            ax.errorbar(
                xs,
                ys,
                yerr=yerr,
                fmt=st["marker"],
                color=st["color"],
                markersize=7.5,
                capsize=2.5,
                elinewidth=1.0,
                linestyle="None",
                zorder=3,
            )
        else:
            ax.scatter(
                xs,
                ys,
                marker=st["marker"],
                color=st["color"],
                s=65,
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )
        for row_id, y_val in zip(xs, ys):
            ax.annotate(
                str(row_id),
                (row_id, y_val),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=6.5,
                color="#222222",
            )

    if ref_val is not None:
        ax.axhline(ref_val, color="gray", linestyle="--", linewidth=1.2, zorder=2)
        ax.text(
            models_df.height + 0.5,
            ref_val,
            ref_label,
            va="center",
            ha="right",
            fontsize=7.0,
            color="#555555",
            backgroundcolor="white",
        )

    if log_y:
        ax.set_yscale("log")
        ylabel += " (log scale)"

    ids = models_df["id"].to_numpy()
    ax.set_xticks(ids)
    ax.set_xticklabels(ids, fontsize=7.5)
    ax.set_xlim(0.2, models_df.height + 0.8)
    ax.set_xlabel("Model ID (see legend below)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    plt.subplots_adjust(left=0.08, right=0.97, top=0.92, bottom=0.30)
    add_bottom_legend(fig, models_df)
    save_both(fig, out_dir, stem, dpi)


def plot_time_vs_energy_vs_accuracy(models_df: pl.DataFrame, out_dir: Path, dpi: int):
    acc_df = models_df.filter(pl.col("accuracy_pct").is_not_null())
    fig, ax = plt.subplots(figsize=(11.5, 7.0))

    for g in GROUP_ORDER:
        sub = acc_df.filter(pl.col("group") == g)
        if sub.height == 0:
            continue
        st = GROUP_STYLE[g]
        acc_vals = sub["accuracy_pct"].to_numpy()
        sizes = 40 + np.clip(acc_vals - 85.0, 1.0, None) * 18.0
        xs = sub["avg_runtime_ms"].to_numpy()
        ys = sub["avg_energy_uJ"].to_numpy()
        ids = sub["id"].to_numpy()
        ax.scatter(
            xs,
            ys,
            s=sizes,
            marker=st["marker"],
            color=st["color"],
            alpha=0.82,
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
        for row_id, xv, yv in zip(ids, xs, ys):
            ax.annotate(
                f"{row_id}",
                (xv, yv),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=6.5,
                color="#111111",
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Average Inference Time (ms, log scale)")
    ax.set_ylabel(r"Average Energy per Inference ($\mu$J, log scale)")
    ax.set_title(
        "Inference Time vs Energy Usage vs Accuracy (DC Motor 51.2 kHz)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    size_note = (
        r"Marker size $\propto$ Accuracy (\%) [range: $\sim$88\% to 100\%]; "
        r"4 DS-* variants without exact match in benchmark CSV are omitted."
    )
    plt.subplots_adjust(left=0.08, right=0.97, top=0.92, bottom=0.30)
    add_bottom_legend(fig, acc_df, extra_note=size_note)
    save_both(fig, out_dir, "06_time_vs_energy_vs_accuracy", dpi)


def plot_peak_vs_avg_current(models_df: pl.DataFrame, out_dir: Path, dpi: int):
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    for g in GROUP_ORDER:
        sub = models_df.filter(pl.col("group") == g)
        if sub.height == 0:
            continue
        st = GROUP_STYLE[g]
        xs = sub["avg_current_mA"].to_numpy()
        ys = sub["avg_peak_mA"].to_numpy()
        ids = sub["id"].to_numpy()
        ax.scatter(
            xs,
            ys,
            s=65,
            marker=st["marker"],
            color=st["color"],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        for row_id, xv, yv in zip(ids, xs, ys):
            ax.annotate(
                str(row_id),
                (xv, yv),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=6.5,
            )

    lo = min(models_df["avg_current_mA"].min(), models_df["avg_peak_mA"].min()) - 2  # pyright: ignore[reportArgumentType]
    hi = max(models_df["avg_current_mA"].max(), models_df["avg_peak_mA"].max()) + 2  # pyright: ignore[reportArgumentType]
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0, alpha=0.5, label="Peak = Avg")
    ax.set_xlabel("Average Current (mA)")
    ax.set_ylabel("Average Peak Current (mA)")
    ax.set_title(
        "Peak Current vs Average Current per Model",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    plt.subplots_adjust(left=0.08, right=0.97, top=0.92, bottom=0.30)
    add_bottom_legend(fig, models_df)
    save_both(fig, out_dir, "07_peak_vs_avg_current", dpi)


def plot_accuracy_vs_energy(models_df: pl.DataFrame, out_dir: Path, dpi: int):
    acc_df = models_df.filter(pl.col("accuracy_pct").is_not_null())
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    for g in GROUP_ORDER:
        sub = acc_df.filter(pl.col("group") == g)
        if sub.height == 0:
            continue
        st = GROUP_STYLE[g]
        xs = sub["avg_energy_uJ"].to_numpy()
        ys = sub["accuracy_pct"].to_numpy()
        ids = sub["id"].to_numpy()
        ax.scatter(
            xs,
            ys,
            s=70,
            marker=st["marker"],
            color=st["color"],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        for row_id, xv, yv in zip(ids, xs, ys):
            ax.annotate(
                str(row_id),
                (xv, yv),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=6.5,
            )

    ax.set_xscale("log")
    ax.set_xlabel(r"Average Energy per Inference ($\mu$J, log scale)")
    ax.set_ylabel(r"Accuracy (\%)")
    ax.set_title(
        "Model Accuracy vs Energy per Inference (DC Motor 51.2 kHz)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    plt.subplots_adjust(left=0.08, right=0.97, top=0.92, bottom=0.30)
    add_bottom_legend(fig, acc_df)
    save_both(fig, out_dir, "08_accuracy_vs_energy", dpi)


# ---------------------------------------------------------------------------
# 4. CLI entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate PNG and PGF benchmark plots from stats-combined.csv and benchmark_all_models.csv using Polars."
    )
    parser.add_argument(
        "--stats",
        type=Path,
        default=Path("stats-combined.csv"),
        help="Path to stats-combined.csv",
    )
    parser.add_argument(
        "--bench",
        type=Path,
        default=Path("benchmark_all_models.csv"),
        help="Path to benchmark_all_models.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("charts"),
        help="Output directory for PNG and PGF files",
    )
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--show", action="store_true", help="Also open the figures")
    args = parser.parse_args()

    if not args.stats.is_file():
        parser.error(f"file not found: {args.stats}")
    if not args.bench.is_file():
        parser.error(f"file not found: {args.bench}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25

    models_df, idle_row = load_data(args.stats, args.bench)
    o, d = args.out_dir, args.dpi

    idle_current_mA = idle_row["avg_current_uA"] / 1000.0 if idle_row else None
    idle_power_mW = idle_row["avg_power_uW"] / 1000.0 if idle_row else None

    plot_metric(
        models_df,
        o,
        d,
        "avg_current_mA",
        "std_current_mA",
        "Average Current (mA)",
        "Average Current to Infer per Model",
        "01_avg_current",
        ref_val=idle_current_mA,
        ref_label=f"IDLE: {idle_current_mA:.1f} mA"
        if idle_current_mA is not None
        else "",
    )
    plot_metric(
        models_df,
        o,
        d,
        "avg_power_mW",
        "std_power_mW",
        "Average Power (mW)",
        "Average Power to Infer per Model",
        "02_avg_power",
        ref_val=idle_power_mW,
        ref_label=f"IDLE: {idle_power_mW:.1f} mW" if idle_power_mW is not None else "",
    )
    plot_metric(
        models_df,
        o,
        d,
        "avg_energy_uJ",
        None,
        r"Average Energy per Inference ($\mu$J)",
        "Average Energy Usage per Model",
        "03_avg_energy",
        log_y=True,
    )
    plot_metric(
        models_df,
        o,
        d,
        "avg_runtime_ms",
        None,
        "Average Runtime per Inference (ms)",
        "Average Time Taken to Infer per Model",
        "04_avg_runtime",
        log_y=True,
    )
    plot_metric(
        models_df,
        o,
        d,
        "peak_to_avg_ratio",
        None,
        "Peak Current / Avg Current Ratio",
        "Peak-to-Average Current Ratio per Model",
        "05_peak_to_avg_ratio",
        ref_val=1.0,
        ref_label="Ratio = 1.0",
    )
    plot_time_vs_energy_vs_accuracy(models_df, o, d)
    plot_peak_vs_avg_current(models_df, o, d)
    plot_accuracy_vs_energy(models_df, o, d)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
