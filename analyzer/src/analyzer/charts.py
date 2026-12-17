import argparse
from pathlib import Path

import matplotlib as mpl

from analyzer import ensure_utf8_stdio
from analyzer.plots_old import avg_peak_arrows_2, dumbbell_delta_2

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

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

COLORS = {"baseline": "#d1495b", "optimized": "#2e86ab"}
VARIANTS = ("baseline", "optimized")
MICRO_SUFFIXES = ("_uA", "_uC", "_uW", "_uJ")
STD_NOTE = "error bars = 1 std across events"
FIG_SIZE = (4.5, 4)


def fmt(v: float) -> str:
    return f"{v:.3g}"


def to_milli(df: pl.DataFrame) -> pl.DataFrame:
    """The stats CSV is in micro units: convert *_uX columns to *_mX."""
    return df.select(
        [
            (pl.col(c) / 1000).alias(f"{c[:-2]}m{c[-1]}")
            if c.endswith(MICRO_SUFFIXES)
            else pl.col(c)
            for c in df.columns
        ]
    )


def load(path: Path):
    df = to_milli(pl.read_csv(path))
    models = df.filter(pl.col("model") != "IDLE")
    idle_df = df.filter(pl.col("model") == "IDLE")
    idle = idle_df.row(0, named=True) if idle_df.height else {}
    # Order models by baseline runtime, slowest first
    base = models.filter(pl.col("variant") == "baseline").sort(
        "avg_runtime_ms", descending=True
    )
    return models, base["model"].to_list(), idle


def idle_val(idle: dict, col: str):
    return None
    v = idle.get(col)
    return None if v is None or v != v else float(v)  # noqa: PLR0124 (this is a NaN check)


def pair(models: pl.DataFrame, col: str, order: list[str]) -> dict[str, np.ndarray]:
    # print(models.columns)
    out = {}
    for var in VARIANTS:
        sub = models.filter(pl.col("variant") == var)
        lookup = dict(zip(sub["model"], sub[col]))
        out[var] = np.array([lookup[m] for m in order], dtype=float)
    return out


def dumbbell_delta(
    fig,
    names,
    data,
    err=None,
    delta_err=None,
    lower_is_better=True,
    xlabel="",
    delta_xlabel="",
    good="#2a9d8f",
    bad="#e76f51",
):
    """Left: baseline vs optimized dumbbell per model (sorted by baseline).
    Right: change from optimization (optimized - baseline) with error bars.
    Bars are faded when |change| is within the error bar (not distinguishable from noise).
    """
    names = [("RF" if n == "RandomForest" else n) for n in names]
    base = np.asarray(data["baseline"], float)
    opt = np.asarray(data["optimized"], float)
    e_b = np.nan_to_num(err["baseline"]) if err is not None else np.zeros_like(base)
    e_o = np.nan_to_num(err["optimized"]) if err is not None else np.zeros_like(opt)

    delta = opt - base
    # best: pass delta_err computed from paired runs; fallback: quadrature sum
    d_err = (
        np.asarray(delta_err, float) if delta_err is not None else np.hypot(e_b, e_o)
    )

    order = np.argsort(base)  # smallest at the bottom, largest on top
    y = np.arange(len(names))
    lab = np.array(names)[order]

    ax1, ax2 = fig.subplots(
        1, 2, sharey=True, gridspec_kw={"width_ratios": [1.4, 1], "wspace": 0.08}
    )

    # --- left: dumbbell ---
    ax1.hlines(y, base[order], opt[order], color="0.7", lw=2.5, zorder=1)
    for var, vals, e in (("baseline", base, e_b), ("optimized", opt, e_o)):
        ax1.errorbar(
            vals[order],
            y,
            xerr=e[order],
            fmt="o",
            ms=6,
            capsize=3,
            color=COLORS[var],
            label=var,
            zorder=3,
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels(lab)
    ax1.set_xlabel(xlabel)
    ax1.grid(axis="x", alpha=0.3)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="best")

    # --- right: change from optimization ---
    d, de = delta[order], d_err[order]
    improved = d < 0 if lower_is_better else d > 0
    colors = np.where(improved, good, bad)
    significant = np.abs(d) > de
    for yi, di, ei, c, sig in zip(y, d, de, colors, significant):
        ax2.barh(
            yi,
            di,
            xerr=ei,
            color=c,
            alpha=1.0 if sig else 0.4,
            capsize=3,
            height=0.6,
            error_kw={"lw": 1.2},
        )
        side = 1 if di >= 0 else -1
        ax2.annotate(
            f"{di:+.2f}",
            (di + side * ei, yi),
            xytext=(side * 4, 0),
            textcoords="offset points",
            ha="left" if side > 0 else "right",
            va="center",
            fontsize=8,
        )
    ax2.axvline(0, color="k", lw=1)
    ax2.set_xlabel(delta_xlabel)
    ax2.grid(axis="x", alpha=0.3)
    ax2.set_axisbelow(True)
    ax2.margins(x=0.25)  # room for the value labels
    ax2.tick_params(axis="y", length=0)

    return fig, (ax1, ax2)


def grouped_bar(
    ax,
    names,
    data,
    err=None,
    idle=None,
    log=False,
    truncate=False,
    ylabel="",
    title="",
):
    """Baseline/optimized bars per model, optional std error bars and IDLE line."""
    x = np.arange(len(names))
    w = 0.38
    lows, highs = [], []
    for off, var in ((-w / 2, "baseline"), (w / 2, "optimized")):
        vals = data[var]
        e = np.nan_to_num(err[var]) if err is not None else np.zeros_like(vals)
        # keep error bars positive on log axes
        low = np.minimum(e, vals * 0.99) if log else e
        yerr = np.vstack([low, e]) if err is not None else None
        bars = ax.bar(
            x + off, vals, w, yerr=yerr, capsize=3, color=COLORS[var], label=var
        )
        for b, v, ee in zip(bars, vals, e):
            ax.annotate(
                fmt(v),
                (b.get_x() + b.get_width() / 2, v + ee),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        lows.append((vals - low).min())
        highs.append((vals + e).max())

    # if idle is not None:
    # ax.axhline(
    #     idle, color="gray", ls="--", lw=1.2, label=f"IDLE ({fmt(idle)})", zorder=4
    # )
    # lows.append(idle)
    # highs.append(idle)

    if log:
        ax.set_yscale("log")
    elif truncate:
        lo, hi = min(lows), max(highs)
        pad = (hi - lo) * 0.15 or hi * 0.01
        ax.set_ylim(lo - pad, hi + pad * 2)
    # ax.text(
    #     0.99,
    #     0.01,
    #     "y-axis truncated",
    #     transform=ax.transAxes,
    #     ha="right",
    #     va="bottom",
    #     fontsize=8,
    #     color="gray",
    # )
    ax.set_xticks(x)
    ax.set_xticklabels([(i if i != "RandomForest" else "RF") for i in names])
    # ax.set_ylabel(ylabel)
    # ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend()


def save(fig, out_dir: Path, name: str, dpi: int, tight=True):
    if tight:
        fig.tight_layout()
    path = out_dir / name
    fig.savefig(path, dpi=dpi)
    print(f"wrote {path}")


def metric_chart(
    models, order, idle, out_dir, dpi, fname, col, std_col, ylabel, title, **kw
):
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    grouped_bar(
        ax,
        order,
        pair(models, col, order),
        err=pair(models, std_col, order),
        idle=None,
        ylabel=ylabel,
        title=f"{title} ({STD_NOTE})",
        **kw,
    )
    save(fig, out_dir, fname, dpi)


def chart_runtime(models, order, idle, out_dir, dpi):
    metric_chart(
        models, order, idle, out_dir, dpi, "01_runtime.pgf",
        "avg_runtime_ms", "std_runtime_ms",
        "average runtime per event (ms, log scale)", "Runtime per inference",
        log=True,
    )  # fmt: skip


def chart_current(models, order, idle, out_dir, dpi):
    # fig = plt.figure(figsize=(394.35522 / 72.27, 3))
    # dumbbell_delta(
    #     fig,
    #     order,
    #     pair(models, "avg_current_mA", order),
    #     err=pair(models, "std_current_mA", order),
    #     lower_is_better=True,
    #     xlabel="average current (mA)",
    #     delta_xlabel="change from optimization (mA)",
    # )
    # save(fig, out_dir, "02_current_old.pgf", dpi)
    TEXT_W_IN = 394.35522 / 72.27

    fig, ax = plt.subplots(figsize=(TEXT_W_IN, 3.2), layout="constrained")
    avg_peak_arrows_2(
        ax,
        order,
        avg=pair(models, "avg_current_mA", order),
        peak=pair(models, "avg_peak_mA", order),  # use your real peak column name
    )
    save(fig, out_dir, "03_avg_vs_peak.pgf", dpi)

    fig = plt.figure(figsize=(TEXT_W_IN, 4.6), layout="constrained")
    dumbbell_delta_2(
        fig,
        order,
        pair(models, "avg_current_mA", order),
        err=pair(models, "std_current_mA", order),
        lower_is_better=True,
        xlabel="average current (mA)",
        delta_xlabel="change from optimization (mA)",
    )
    save(fig, out_dir, "02_current.pgf", dpi, tight=False)


def chart_power(models, order, idle, out_dir, dpi):
    metric_chart(
        models, order, idle, out_dir, dpi, "03_power.pgf",
        "avg_power_mW", "std_power_mW",
        "average power (mW)", "Average power during event",
        truncate=True,
    )  # fmt: skip


def chart_energy(models, order, idle, out_dir, dpi):
    metric_chart(
        models, order, idle, out_dir, dpi, "04_energy.pgf",
        "avg_energy_mJ", "std_energy_mJ",
        "average energy per event (mJ, log scale)", "Energy per inference",
        log=True,
    )  # fmt: skip


def chart_charge(models, order, idle, out_dir, dpi):
    metric_chart(
        models, order, idle, out_dir, dpi, "05_charge.pgf",
        "avg_charge_mC", "std_charge_mC",
        "average charge per event (mC, log scale)", "Charge per inference",
        log=True,
    )  # fmt: skip


def chart_improvement(models, order, out_dir, dpi):
    rt = pair(models, "avg_runtime_ms", order)
    ch = pair(models, "avg_charge_mC", order)
    cu = pair(models, "avg_current_mA", order)

    panels = [
        (
            "Runtime speedup (baseline / optimized)",
            rt["baseline"] / rt["optimized"],
            "×",
            True,
        ),
        (
            "Charge reduction (baseline / optimized)",
            ch["baseline"] / ch["optimized"],
            "×",
            True,
        ),
        (
            "Average current change (%)",
            (cu["optimized"] / cu["baseline"] - 1) * 100,
            "%",
            False,
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    x = np.arange(len(order))
    for ax, (title, vals, unit, log) in zip(axes, panels):
        colors = [
            COLORS["optimized"] if (v > 1 if log else v < 0) else COLORS["baseline"]
            for v in vals
        ]
        bars = ax.bar(x, vals, color=colors)
        for b, v in zip(bars, vals):
            label = f"{v:.1f}×" if unit == "×" else f"{v:+.1f}%"
            ax.annotate(
                label,
                (b.get_x() + b.get_width() / 2, v),
                xytext=(0, 3 if v >= 0 else -10),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        if log:
            ax.set_yscale("log")
        else:
            ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=20)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    save(fig, out_dir, "06_improvement.pgf", dpi)


def chart_tradeoff(models, idle, out_dir, dpi):
    fig, ax = plt.subplots(figsize=(9, 6))
    for var in VARIANTS:
        sub = models.filter(pl.col("variant") == var)
        xerr = np.nan_to_num(sub["std_runtime_ms"].to_numpy().astype(float))
        yerr = np.nan_to_num(sub["std_current_mA"].to_numpy().astype(float))
        xv_all = sub["avg_runtime_ms"].to_numpy().astype(float)
        # keep x error bars positive on the log axis
        xlow = np.minimum(xerr, xv_all * 0.99)
        ax.errorbar(
            xv_all,
            sub["avg_current_mA"],
            xerr=np.vstack([xlow, xerr]),
            yerr=yerr,
            fmt="o",
            ms=8,
            capsize=3,
            color=COLORS[var],
            label=var,
            zorder=3,
        )
        for m, xv, yv in zip(
            sub["model"], sub["avg_runtime_ms"], sub["avg_current_mA"]
        ):
            ax.annotate(
                m, (xv, yv), xytext=(5, 5), textcoords="offset points", fontsize=8
            )
    iv = idle_val(idle, "avg_current_mA")
    if iv is not None:
        ax.axhline(iv, color="gray", ls="--", lw=1.2, label=f"IDLE ({fmt(iv)} mA)")
    ax.set_xscale("log")
    ax.set_xlabel("average runtime (ms, log scale)")
    ax.set_ylabel("average current (mA)")
    ax.set_title(f"Runtime vs. current ({STD_NOTE})")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, out_dir, "07_runtime_vs_current.pgf", dpi)


def chart_event_counts(models, order, out_dir, dpi):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    grouped_bar(
        ax,
        order,
        pair(models, "events", order),
        ylabel="events detected",
        title="Events detected per pattern (sanity check)",
    )
    save(fig, out_dir, "08_event_counts.pgf", dpi)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Charts (milli units) from the per-pattern stats CSV."
    )
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("charts"))
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--show", action="store_true", help="also open the figures")
    args = parser.parse_args()

    ensure_utf8_stdio()

    if not args.csv_path.is_file():
        parser.error(f"file not found: {args.csv_path}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    models, order, idle = load(args.csv_path)
    o, d = args.out_dir, args.dpi

    chart_runtime(models, order, idle, o, d)
    chart_current(models, order, idle, o, d)
    chart_power(models, order, idle, o, d)
    chart_energy(models, order, idle, o, d)
    chart_charge(models, order, idle, o, d)
    chart_improvement(models, order, o, d)
    chart_tradeoff(models, idle, o, d)
    chart_event_counts(models, order, o, d)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
