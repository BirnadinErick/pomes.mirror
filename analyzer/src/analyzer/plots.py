"""
plots.py - ESP32 / Akida AKD1500 benchmark plots (v3)

Chart families
  A. bar + range ("dumbbell-bar") charts, one per metric, all 28 models
       bar          = mean
       black dumbbell = mean -/+ std
       open diamond  = max peak (current / power only), dotted stem from the mean
  B. baseline vs optimized pairs (grouped bars, small multiples) + % change chart
       Akida models are shown as extra reference bars (they have no baseline/optimized pair)
  C. 2D-CNN precision study: FP32 vs INT8 (ESP32) vs Akida 4-bit, per input family
       grouped bars per metric + gain-factor chart (FP32 / x)

Usage
  python plots.py --stats stats-combined.csv --bench benchmark_all_models.csv \
                  --out-dir charts --dpi 300            # PNG
  python plots.py ... --pgf                             # PNG + PGF (needs LaTeX)
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import polars as pl

# ---------------------------------------------------------------------------
# 0. Styling
# ---------------------------------------------------------------------------
GROUP_STYLE = {
    "Classical ML (ESP32)": {"color": "#1f77b4", "marker": "o"},
    "Tiny MLP (ESP32)": {"color": "#9467bd", "marker": "D"},
    "1D CNN (ESP32)": {"color": "#ff7f0e", "marker": "s"},
    "2D CNN (FP32)": {"color": "#d62728", "marker": "^"},
    "2D CNN (Quantized)": {"color": "#8c564b", "marker": "v"},
    "2D CNN (Akida AKD1500)": {"color": "#2ca02c", "marker": "P"},
}
GROUP_ORDER = list(GROUP_STYLE)
GROUP_ORD_MAP = {g: i for i, g in enumerate(GROUP_ORDER)}

C_BASE, C_OPT = "#9aa5b1", "#1f77b4"
C_FP32 = GROUP_STYLE["2D CNN (FP32)"]["color"]
C_INT8 = GROUP_STYLE["2D CNN (Quantized)"]["color"]
C_AKD = GROUP_STYLE["2D CNN (Akida AKD1500)"]["color"]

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

# Baseline/optimized pairs (stats-combined `model` values)
PAIR_MODELS = [
    ("LDA", "LDA"),
    ("RandomForest", "Random Forest"),
    ("SVM", "SVM"),
    ("XGBoost", "XGBoost"),
    ("NN", "Tiny MLP"),
    ("1DCNN", "1D CNN"),
]
# Akida reference bars shown next to the pairs (they have no baseline/optimized split)
PAIR_AKIDA_REFS = [("STFT", "Akida\nSTFT"), ("CWT", "Akida\nCWT")]

# 2D-CNN precision families: (family, FP32 variant, INT8 variant, Akida variant)
# DS-* (FP32/INT8) are matched with Akida "KWS-*" (DS-CNN keyword-spotting nets) - adjust if wrong.
CNN_FAMILIES = [
    ("STFT", "STFT", "STFT33 Quantized", "STFT"),
    ("CWT", "CWT", "CWT125 Quantized", "CWT"),
    ("DS-STFT", "DS-STFT", "DSSTFT Quantized", "KWS-STFT"),
    ("DS-CWT", "DS-CWT", "DSCWT Quantized", "KWS-CWT"),
    ("VGG-STFT", None, None, "VGG-STFT"),
    ("VGG-CWT", None, None, "VGG-CWT"),
]

LATEX = False


def tx(s: str) -> str:
    """Make a label safe for both plain and usetex rendering."""
    if LATEX:
        return s.replace("%", r"\%").replace("µ", r"$\mu$").replace("×", r"$\times$")
    return s.replace(r"\%", "%")


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------
def load_data(stats_path: Path, bench_path: Path):
    stats = pl.read_csv(stats_path)
    stats = stats.rename({c: c.strip() for c in stats.columns})
    bench = pl.read_csv(bench_path, separator=";")
    bench = bench.rename({c: c.strip() for c in bench.columns})

    idle = stats.filter(pl.col("model") == "IDLE")
    idle_row = idle.row(0, named=True) if idle.height else {}
    models = stats.filter(pl.col("model") != "IDLE")

    bench_dc = bench.filter(
        pl.col("Dataset").str.contains("DC Motor", literal=True)
    ).with_columns(
        pl.col("Accuracy (%)")
        .cast(pl.Utf8)
        .str.replace_all(",", ".")
        .cast(pl.Float64, strict=False)
        .alias("accuracy_pct")
    )
    lookup = (
        pl.DataFrame(
            [
                {"model": m, "variant": v, "Platform": p, "Model": mm, "Regime": r}
                for (m, v), (p, mm, r) in ACC_LOOKUP.items()
            ]
        )
        .join(
            bench_dc.select(["Platform", "Model", "Regime", "accuracy_pct"]),
            on=["Platform", "Model", "Regime"],
            how="left",
        )
        .select(["model", "variant", "accuracy_pct"])
        .unique(subset=["model", "variant"], keep="first")
    )

    models = (
        models.join(lookup, on=["model", "variant"], how="left")
        .with_columns(
            (pl.col("avg_current_uA") / 1e3).alias("avg_current_mA"),
            (pl.col("std_current_uA") / 1e3).alias("std_current_mA"),
            (pl.col("avg_peak_uA") / 1e3).alias("avg_peak_mA"),
            (pl.col("max_peak_uA") / 1e3).alias("max_peak_mA"),
            (pl.col("avg_power_uW") / 1e3).alias("avg_power_mW"),
            (pl.col("std_power_uW") / 1e3).alias("std_power_mW"),
            (pl.col("max_peak_power_uW") / 1e3).alias("max_peak_power_mW"),
            # CSV's avg_peak_ratio is avg/peak; recompute Peak/Avg (> 1)
            (pl.col("avg_peak_uA") / pl.col("avg_current_uA")).alias(
                "peak_to_avg_ratio"
            ),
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
                "{}. {} ({})", pl.col("id"), pl.col("model"), pl.col("variant")
            ).alias("label")
        )
    )
    return models, idle_row


def num(row: dict | None, key: str | None) -> float:
    if row is None or key is None:
        return np.nan
    v = row.get(key)
    return np.nan if v is None else float(v)


# ---------------------------------------------------------------------------
# 2. Shared helpers
# ---------------------------------------------------------------------------
def save(fig, out_dir: Path, stem: str, dpi: int, pgf: bool):
    exts = [".png"] + ([".pgf"] if pgf else [])
    for ext in exts:
        p = out_dir / f"{stem}{ext}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        print("wrote", p)
    import matplotlib.pyplot as plt

    plt.close(fig)


def group_legend(fig, groups_present, y=0.0, ncol=3):
    from matplotlib.lines import Line2D

    h = [
        Line2D(
            [],
            [],
            color=GROUP_STYLE[g]["color"],
            marker=GROUP_STYLE[g]["marker"],
            linestyle="None",
            markersize=7,
            label=g,
        )
        for g in GROUP_ORDER
        if g in groups_present
    ]
    fig.legend(
        handles=h,
        loc="upper center",
        ncol=ncol,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, y),
    )


# ---------------------------------------------------------------------------
# 3. Family A - bar + range (dumbbell) per metric
# ---------------------------------------------------------------------------
METRIC_SPECS = [
    {
        "stem": "A1_avg_current",
        "avg": "avg_current_mA",
        "std": "std_current_mA",
        "mx": "max_peak_mA",
        "label": "Average current (mA)",
        "title": "Average current per model",
        "idle": "current",
        "log": False,
    },
    {
        "stem": "A2_avg_power",
        "avg": "avg_power_mW",
        "std": "std_power_mW",
        "mx": "max_peak_power_mW",
        "label": "Average power (mW)",
        "title": "Average power per model",
        "idle": "power",
        "log": False,
    },
    {
        "stem": "A3_avg_energy",
        "avg": "avg_energy_uJ",
        "std": "std_energy_uJ",
        "mx": None,
        "label": "Energy per inference (µJ, log)",
        "title": "Energy per inference per model",
        "idle": None,
        "log": True,
    },
    {
        "stem": "A4_avg_runtime",
        "avg": "avg_runtime_ms",
        "std": "std_runtime_ms",
        "mx": None,
        "label": "Runtime per inference (ms, log)",
        "title": "Inference time per model",
        "idle": None,
        "log": True,
    },
]


def bar_range_chart(df: pl.DataFrame, spec: dict, idle_row: dict, out_dir, dpi, pgf):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n = df.height
    y = np.arange(n)
    mean = df[spec["avg"]].cast(pl.Float64).to_numpy()
    std = df[spec["std"]].cast(pl.Float64).to_numpy()
    std = np.nan_to_num(std)
    groups = df["group"].to_list()
    colors = [GROUP_STYLE[g]["color"] for g in groups]
    markers = [GROUP_STYLE[g]["marker"] for g in groups]
    log = spec["log"]

    fig, ax = plt.subplots(figsize=(11, 0.33 * n + 2.4))
    hi = mean + std
    lo = np.maximum(mean - std, mean * 0.05) if log else mean - std
    mx = df[spec["mx"]].cast(pl.Float64).to_numpy() if spec["mx"] else None

    if log:
        ax.set_xscale("log")
        base = min(lo.min(), mean.min()) * 0.5
    else:
        base = 0.0
    ax.barh(
        y,
        mean - base,
        left=base,
        height=0.68,
        color=colors,
        alpha=0.30,
        edgecolor=colors,
        linewidth=0.8,
        zorder=2,
    )

    # std dumbbell
    ax.hlines(y, lo, hi, color="black", linewidth=1.5, zorder=4)
    ax.scatter(np.r_[lo, hi], np.r_[y, y], s=12, color="black", zorder=5)
    # mean marker with group symbol
    for yi, m, c, mk in zip(y, mean, colors, markers):
        ax.scatter(
            m, yi, marker=mk, s=42, color=c, edgecolor="white", linewidth=0.6, zorder=6
        )
    # max-peak range
    if mx is not None:
        ax.hlines(y, mean, mx, color=colors, linestyle=":", linewidth=1.3, zorder=3)
        ax.scatter(
            mx,
            y,
            marker="D",
            s=26,
            facecolor="white",
            edgecolor=colors,
            linewidth=1.2,
            zorder=6,
        )

    # idle reference
    ref = None
    if spec["idle"] == "current" and idle_row:
        ref = idle_row["avg_current_uA"] / 1e3
    if spec["idle"] == "power" and idle_row:
        ref = idle_row["avg_power_uW"] / 1e3
    if ref is not None:
        ax.axvline(ref, color="gray", linestyle="--", linewidth=1.2, zorder=1)
        ax.text(
            ref,
            -0.9,
            tx(f"IDLE {ref:.1f}"),
            color="#555",
            fontsize=7,
            ha="center",
            va="bottom",
        )

    # group separators
    for i in range(1, n):
        if groups[i] != groups[i - 1]:
            ax.axhline(i - 0.5, color="#888", linewidth=0.6, zorder=1)

    ax.set_yticks(y)
    ax.set_yticklabels([tx(s) for s in df["label"].to_list()], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_ylim(n - 0.4, -1.1)
    ax.set_xlabel(tx(spec["label"]))
    fig.suptitle(tx(spec["title"]), fontsize=12, fontweight="bold", y=0.995)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    if not log:
        ax.set_xlim(left=0)

    handles = [
        Line2D(
            [],
            [],
            color="black",
            linewidth=1.5,
            marker="o",
            markersize=3,
            label=tx("mean ± std"),
        )
    ]
    if mx is not None:
        handles.append(
            Line2D(
                [],
                [],
                color="gray",
                linestyle=":",
                marker="D",
                markerfacecolor="white",
                markersize=5,
                label="max peak (range)",
            )
        )
    ax.legend(handles=handles, loc="lower right", fontsize=7.5, framealpha=0.9)
    group_legend(fig, set(groups), y=0.97, ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out_dir, spec["stem"], dpi, pgf)


# ---------------------------------------------------------------------------
# 4. Generic grouped-bar panel
# ---------------------------------------------------------------------------
def draw_bars(ax, bars, ylabel, log=False):
    """bars: list of dict(x, h, err, color). NaN heights are skipped."""
    for b in bars:
        if np.isnan(b["h"]):
            continue
        ax.bar(
            b["x"],
            b["h"],
            width=b.get("w", 0.36),
            color=b["color"],
            alpha=0.9,
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
        e = b.get("err", np.nan)
        if not np.isnan(e) and e > 0:
            lo = min(e, b["h"] * 0.9) if log else e
            ax.errorbar(
                b["x"],
                b["h"],
                yerr=[[lo], [e]],
                color="black",
                capsize=2.5,
                linewidth=1.0,
                zorder=4,
            )
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(tx(ylabel), fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7)


PANEL_METRICS = [
    ("avg_runtime_ms", "std_runtime_ms", "Runtime (ms, log)", True),
    ("avg_energy_uJ", "std_energy_uJ", "Energy (µJ, log)", True),
    ("avg_current_mA", "std_current_mA", "Avg current (mA)", False),
    ("avg_power_mW", "std_power_mW", "Avg power (mW)", False),
    ("peak_to_avg_ratio", None, "Peak / Avg current", False),
    ("accuracy_pct", None, "Accuracy (%)", False),
]


def row_index(df: pl.DataFrame) -> dict:
    return {(r["model"], r["variant"]): r for r in df.iter_rows(named=True)}


# ---------------------------------------------------------------------------
# 5. Family B - baseline vs optimized
# ---------------------------------------------------------------------------
def pairs_chart(df, out_dir, dpi, pgf):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    idx = row_index(df)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
    for ax, (avg, std, ylabel, log) in zip(axes.ravel(), PANEL_METRICS):
        bars, ticks, tlabels = [], [], []
        for i, (m, nice) in enumerate(PAIR_MODELS):
            b, o = idx.get((m, "baseline")), idx.get((m, "optimized"))
            bars.append(
                {"x": i - 0.2, "h": num(b, avg), "err": num(b, std), "color": C_BASE}
            )
            bars.append(
                {"x": i + 0.2, "h": num(o, avg), "err": num(o, std), "color": C_OPT}
            )
            ticks.append(i)
            tlabels.append(nice)
        k0 = len(PAIR_MODELS) + 0.4
        for j, (var, nice) in enumerate(PAIR_AKIDA_REFS):
            r = idx.get(("2DCNN-AKD", var))
            bars.append(
                {
                    "x": k0 + j,
                    "h": num(r, avg),
                    "err": num(r, std),
                    "color": C_AKD,
                    "w": 0.5,
                }
            )
            ticks.append(k0 + j)
            tlabels.append(nice)
        draw_bars(ax, bars, ylabel, log)
        ax.axvline(
            len(PAIR_MODELS) - 0.4 + 0.2, color="#999", linestyle=":", linewidth=0.8
        )
        ax.set_xticks(ticks)
        ax.set_xticklabels(tlabels, fontsize=7, rotation=30, ha="right")
        if avg == "peak_to_avg_ratio":
            ax.set_ylim(1.0, None)
        if avg == "accuracy_pct":
            ax.set_ylim(85, 100.5)
    fig.legend(
        handles=[
            Patch(color=C_BASE, label="Baseline"),
            Patch(color=C_OPT, label="Optimized"),
            Patch(color=C_AKD, label="Akida AKD1500 (reference)"),
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.suptitle(
        "Baseline vs optimized (bars = mean, whiskers = +/- std)",
        fontsize=12,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out_dir, "B1_baseline_vs_optimized", dpi, pgf)


def pairs_delta_chart(df, out_dir, dpi, pgf):
    import matplotlib.pyplot as plt

    idx = row_index(df)
    specs = [
        ("avg_runtime_ms", "Runtime change (%)", True, "pct"),
        ("avg_energy_uJ", "Energy change (%)", True, "pct"),
        ("avg_current_mA", "Avg-current change (%)", True, "pct"),
        ("accuracy_pct", "Accuracy change (pp)", False, "abs"),
    ]
    names = [n for _, n in PAIR_MODELS]
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    for ax, (col, xl, lower_better, kind) in zip(axes, specs):
        vals = []
        for m, _ in PAIR_MODELS:
            b, o = (
                num(idx.get((m, "baseline")), col),
                num(idx.get((m, "optimized")), col),
            )
            vals.append((o - b) / b * 100 if kind == "pct" else o - b)
        vals = np.array(vals)
        good = vals < 0 if lower_better else vals > 0
        cols = np.where(good, "#2ca02c", "#d62728")
        ax.barh(
            y,
            np.nan_to_num(vals),
            color=cols,
            alpha=0.85,
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
        ax.axvline(0, color="black", linewidth=0.8)
        for yi, v in zip(y, vals):
            if np.isnan(v):
                ax.text(0, yi, "n/a", va="center", ha="left", fontsize=7, color="#666")
                continue
            txt = f"{v:+.0f}%" if kind == "pct" else f"{v:+.1f}"
            ax.text(
                v,
                yi,
                " " + tx(txt) + " ",
                va="center",
                ha="left" if v >= 0 else "right",
                fontsize=7,
            )
        ax.set_xlabel(tx(xl), fontsize=8)
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        ax.margins(x=0.25)
        ax.tick_params(labelsize=7)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Effect of optimization (green = improvement, red = regression)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, out_dir, "B2_optimization_delta", dpi, pgf)


# ---------------------------------------------------------------------------
# 6. Family C - 2D CNN precision study (FP32 vs INT8 vs Akida)
# ---------------------------------------------------------------------------
def cnn_precision_chart(df, out_dir, dpi, pgf):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    idx = row_index(df)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
    for ax, (avg, std, ylabel, log) in zip(axes.ravel(), PANEL_METRICS):
        bars, ticks, tl = [], [], []
        for i, (fam, fp, q, ak) in enumerate(CNN_FAMILIES):
            rows = [
                (idx.get(("2DCNN", fp)) if fp else None, C_FP32, -0.27),
                (idx.get(("2DCNN", q)) if q else None, C_INT8, 0.0),
                (idx.get(("2DCNN-AKD", ak)), C_AKD, 0.27),
            ]
            for r, c, off in rows:
                bars.append(
                    {
                        "x": i + off,
                        "h": num(r, avg),
                        "err": num(r, std),
                        "color": c,
                        "w": 0.25,
                    }
                )
            ticks.append(i)
            tl.append(fam)
        draw_bars(ax, bars, ylabel, log)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tl, fontsize=7.5, rotation=20, ha="right")
        if avg == "peak_to_avg_ratio":
            ax.set_ylim(1.0, None)
        if avg == "accuracy_pct":
            ax.set_ylim(85, 100.5)
            ax.text(
                0.98,
                0.04,
                "no accuracy for DS-* FP32/INT8",
                transform=ax.transAxes,
                fontsize=6.5,
                ha="right",
                color="#666",
            )
    fig.legend(
        handles=[
            Patch(color=C_FP32, label="FP32 (ESP32)"),
            Patch(color=C_INT8, label="INT8 quantized (ESP32)"),
            Patch(color=C_AKD, label="Akida AKD1500 (4-bit)"),
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.suptitle(
        "2D CNN precision study per input family (bars = mean, whiskers = +/- std)",
        fontsize=12,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out_dir, "C1_cnn_precision_panels", dpi, pgf)


def cnn_gain_chart(df, out_dir, dpi, pgf):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    idx = row_index(df)
    fams = [f for f in CNN_FAMILIES if f[1] is not None]
    specs = [
        ("avg_runtime_ms", "Speed-up vs FP32 (× faster, log)"),
        ("avg_energy_uJ", "Energy saving vs FP32 (× less, log)"),
    ]
    y = np.arange(len(fams))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (col, xl) in zip(axes, specs):
        for off, key, c in ((-0.19, "int8", C_INT8), (0.19, "akd", C_AKD)):
            gains = []
            for fam, fp, q, ak in fams:
                base = num(idx.get(("2DCNN", fp)), col)
                other = (
                    num(idx.get(("2DCNN", q)), col)
                    if key == "int8"
                    else num(idx.get(("2DCNN-AKD", ak)), col)
                )
                gains.append(base / other)
            gains = np.array(gains)
            ax.barh(
                y + off,
                gains,
                height=0.36,
                color=c,
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
            )
            for yi, g in zip(y + off, gains):
                ax.text(g, yi, tx(f" {g:.1f}×"), va="center", fontsize=7)
        ax.set_xscale("log")
        ax.axvline(1, color="black", linewidth=1.0)
        ax.set_xlabel(tx(xl), fontsize=9)
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        ax.margins(x=0.2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f[0] for f in fams])
    axes[0].invert_yaxis()
    fig.legend(
        handles=[
            Patch(color=C_INT8, label="INT8 quantized (ESP32)"),
            Patch(color=C_AKD, label="Akida AKD1500 (4-bit)"),
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        "Gain over the FP32 baseline (values > 1 = better than FP32)",
        fontsize=12,
        fontweight="bold",
        y=1.07,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out_dir, "C2_cnn_gain_vs_fp32", dpi, pgf)


# ---------------------------------------------------------------------------
# 7. CLI
# ---------------------------------------------------------------------------
def main():
    global LATEX
    ap = argparse.ArgumentParser(
        description="Benchmark plots (bar+range, pairs, CNN precision)."
    )
    ap.add_argument("--stats", type=Path, default=Path("stats-combined.csv"))
    ap.add_argument("--bench", type=Path, default=Path("benchmark_all_models.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("charts"))
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument(
        "--pgf", action="store_true", help="also export .pgf (requires LaTeX)"
    )
    args = ap.parse_args()
    for p in (args.stats, args.bench):
        if not p.is_file():
            ap.error(f"file not found: {p}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.pgf:
        LATEX = True
        mpl.use("pgf")
        mpl.rcParams.update(
            {
                "pgf.texsystem": "pdflatex",
                "font.family": "serif",
                "text.usetex": True,
                "pgf.rcfonts": False,
            }
        )
    else:
        mpl.use("Agg")
        mpl.rcParams["font.family"] = "serif"
    mpl.rcParams["axes.grid"] = False

    df, idle_row = load_data(args.stats, args.bench)
    o, d, p = args.out_dir, args.dpi, args.pgf

    for spec in METRIC_SPECS:
        bar_range_chart(df, spec, idle_row, o, d, p)
    pairs_chart(df, o, d, p)
    pairs_delta_chart(df, o, d, p)
    cnn_precision_chart(df, o, d, p)
    cnn_gain_chart(df, o, d, p)


if __name__ == "__main__":
    main()
