import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

COLORS = {"baseline": "#d1495b", "optimized": "#2e86ab"}
VARIANTS = ("baseline", "optimized")


def fmt(v: float) -> str:
    return f"{v:.3g}"


def load(path: Path):
    df = pl.read_csv(path)
    models = df.filter(pl.col("model") != "IDLE")
    idle = df.filter(pl.col("model") == "IDLE")
    idle_current = idle["avg_current_uA"][0] if idle.height else None
    # Order models by baseline runtime, slowest first
    base = models.filter(pl.col("variant") == "baseline").sort(
        "avg_runtime_ms", descending=True
    )
    return models, base["model"].to_list(), idle_current


def pair(models: pl.DataFrame, col: str, order: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for var in VARIANTS:
        sub = models.filter(pl.col("variant") == var)
        lookup = dict(zip(sub["model"], sub[col]))
        out[var] = np.array([lookup[m] for m in order], dtype=float)
    return out


def grouped_bar(ax, names, data, err=None, log=False, ylabel="", title=""):
    x = np.arange(len(names))
    w = 0.38
    for off, var in ((-w / 2, "baseline"), (w / 2, "optimized")):
        vals = data[var]
        yerr = None
        if err is not None:
            up = err[var]
            low = np.minimum(up, vals * 0.99)  # keep error bars positive on log axes
            yerr = np.vstack([low, up])
        bars = ax.bar(
            x + off, vals, w, yerr=yerr, capsize=3, color=COLORS[var], label=var
        )
        for b, v in zip(bars, vals):
            ax.annotate(
                fmt(v),
                (b.get_x() + b.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    if log:
        ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend()


def save(fig, out_dir: Path, name: str, dpi: int):
    fig.tight_layout()
    path = out_dir / name
    fig.savefig(path, dpi=dpi)
    print(f"wrote {path}")


def chart_runtime(models, order, out_dir, dpi):
    fig, ax = plt.subplots(figsize=(9, 5))
    grouped_bar(
        ax,
        order,
        pair(models, "avg_runtime_ms", order),
        err=pair(models, "std_runtime_ms", order),
        log=True,
        ylabel="average runtime per event (ms, log scale)",
        title="Runtime per inference (error bars = 1 std)",
    )
    save(fig, out_dir, "01_runtime.png", dpi)


def chart_charge(models, order, out_dir, dpi):
    fig, ax = plt.subplots(figsize=(9, 5))
    grouped_bar(
        ax,
        order,
        pair(models, "avg_charge_uC", order),
        log=True,
        ylabel="average charge per event (µC, log scale)",
        title="Charge per inference",
    )
    save(fig, out_dir, "02_charge.png", dpi)


def chart_current(models, order, idle_current, out_dir, dpi):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col, label in (
        (axes[0], "avg_current_uA", "average current (µA)"),
        (axes[1], "max_peak_uA", "peak current (µA)"),
    ):
        data = pair(models, col, order)
        grouped_bar(
            ax,
            order,
            data,
            ylabel=label,
            title=label.replace(" (µA)", "") + " during event",
        )
        lo = min(d.min() for d in data.values())
        hi = max(d.max() for d in data.values())
        if col == "avg_current_uA" and idle_current is not None:
            ax.axhline(
                idle_current,
                color="gray",
                ls="--",
                lw=1,
                label=f"IDLE avg ({idle_current:,.0f} µA)",
            )
            lo = min(lo, idle_current)
            ax.legend()
        pad = (hi - lo) * 0.15 or hi * 0.01
        ax.set_ylim(lo - pad, hi + pad * 2)
        ax.text(
            0.99,
            0.01,
            "y-axis truncated",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="gray",
        )
    save(fig, out_dir, "03_current.png", dpi)


def chart_improvement(models, order, out_dir, dpi):
    rt = pair(models, "avg_runtime_ms", order)
    ch = pair(models, "avg_charge_uC", order)
    cu = pair(models, "avg_current_uA", order)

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
    save(fig, out_dir, "04_improvement.png", dpi)


def chart_tradeoff(models, idle_current, out_dir, dpi):
    fig, ax = plt.subplots(figsize=(9, 6))
    for var in VARIANTS:
        sub = models.filter(pl.col("variant") == var)
        ax.scatter(
            sub["avg_runtime_ms"],
            sub["avg_current_uA"],
            s=70,
            color=COLORS[var],
            label=var,
            zorder=3,
        )
        for m, xv, yv in zip(
            sub["model"], sub["avg_runtime_ms"], sub["avg_current_uA"]
        ):
            ax.annotate(
                m, (xv, yv), xytext=(5, 5), textcoords="offset points", fontsize=8
            )
    if idle_current is not None:
        ax.axhline(idle_current, color="gray", ls="--", lw=1, label="IDLE avg")
    ax.set_xscale("log")
    ax.set_xlabel("average runtime (ms, log scale)")
    ax.set_ylabel("average current (µA)")
    ax.set_title("Runtime vs. current")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, out_dir, "05_runtime_vs_current.png", dpi)


def chart_event_counts(models, order, out_dir, dpi):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    grouped_bar(
        ax,
        order,
        pair(models, "events", order),
        ylabel="events detected",
        title="Events detected per pattern (sanity check)",
    )
    save(fig, out_dir, "06_event_counts.png", dpi)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Charts from the per-pattern stats CSV."
    )
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("charts"))
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--show", action="store_true", help="also open the figures")
    args = parser.parse_args()

    if not args.csv_path.is_file():
        parser.error(f"file not found: {args.csv_path}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    models, order, idle_current = load(args.csv_path)

    chart_runtime(models, order, args.out_dir, args.dpi)
    chart_charge(models, order, args.out_dir, args.dpi)
    chart_current(models, order, idle_current, args.out_dir, args.dpi)
    chart_improvement(models, order, args.out_dir, args.dpi)
    chart_tradeoff(models, idle_current, args.out_dir, args.dpi)
    chart_event_counts(models, order, args.out_dir, args.dpi)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
