import numpy as np
from matplotlib.lines import Line2D

COLORS = {"baseline": "#d1495b", "optimized": "#2e86ab"}


def dumbbell_delta_2(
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
    names = [("RF" if n == "RandomForest" else n) for n in names]
    base = np.asarray(data["baseline"], float)
    opt = np.asarray(data["optimized"], float)
    e_b = np.nan_to_num(err["baseline"]) if err is not None else np.zeros_like(base)
    e_o = np.nan_to_num(err["optimized"]) if err is not None else np.zeros_like(opt)

    delta = opt - base
    d_err = (
        np.asarray(delta_err, float) if delta_err is not None else np.hypot(e_b, e_o)
    )

    order = np.argsort(base)
    y = np.arange(len(names))
    lab = np.array(names)[order]

    ax1, ax2 = fig.subplots(2, 1)  # two rows, each with its own y axis

    # --- top: dumbbell ---
    ax1.hlines(y, base[order], opt[order], color="0.7", lw=2.5, zorder=1)
    for var, vals, e in (("baseline", base, e_b), ("optimized", opt, e_o)):
        ax1.errorbar(
            vals[order],
            y,
            xerr=e[order],
            fmt="o",
            ms=5,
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
    ax1.legend(frameon=False, loc="lower right")

    # --- bottom: change ---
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
    ax2.set_yticks(y)
    ax2.set_yticklabels(lab)
    ax2.set_xlabel(delta_xlabel)
    ax2.grid(axis="x", alpha=0.3)
    ax2.set_axisbelow(True)
    ax2.margins(x=0.2)

    return fig, (ax1, ax2)


def avg_peak_arrows(ax, names, avg, peak, idle_avg=None, idle_peak=None):
    """avg/peak: dicts with 'baseline' and 'optimized' arrays."""
    names = [("RF" if n == "RandomForest" else n) for n in names]
    for i, n in enumerate(names):
        ax.annotate(
            "",
            xy=(avg["optimized"][i], peak["optimized"][i]),
            xytext=(avg["baseline"][i], peak["baseline"][i]),
            arrowprops={"arrowstyle": "->", "color": "0.3", "lw": 1.2},
        )
        ax.scatter(
            avg["baseline"][i], peak["baseline"][i], color=COLORS["baseline"], zorder=3
        )
        ax.scatter(
            avg["optimized"][i],
            peak["optimized"][i],
            color=COLORS["optimized"],
            zorder=3,
        )
        ax.annotate(
            n,
            (avg["baseline"][i], peak["baseline"][i]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    lo = min(np.min(avg["baseline"]), np.min(avg["optimized"]))
    hi = max(np.max(peak["baseline"]), np.max(peak["optimized"]))
    ax.plot([lo, hi], [lo, hi], color="0.7", ls=":", lw=1)  # peak = avg
    ax.set_xlabel("average current (mA)")
    ax.set_ylabel("peak current (mA)")
    ax.grid(alpha=0.3)


def avg_peak_arrows_2(ax, names, avg, peak):
    """Numbered baseline->optimized arrows; model key in a legend (bottom right)."""
    names = [("RF" if n == "RandomForest" else n) for n in names]

    for i, n in enumerate(names):
        xb, yb = avg["baseline"][i], peak["baseline"][i]
        xo, yo = avg["optimized"][i], peak["optimized"][i]

        ax.annotate(
            "",
            xy=(xo, yo),
            xytext=(xb, yb),
            arrowprops={
                "arrowstyle": "->",
                "color": "0.3",
                "lw": 1.0,
                "shrinkA": 3,
                "shrinkB": 3,
            },
        )
        ax.scatter(xb, yb, s=28, color=COLORS["baseline"], zorder=3)
        ax.scatter(xo, yo, s=28, color=COLORS["optimized"], zorder=3)

        # number at the arrow midpoint, offset perpendicular to the arrow
        mx, my = (xb + xo) / 2, (yb + yo) / 2
        dx, dy = xo - xb, yo - yb
        norm = np.hypot(dx, dy) or 1.0
        px, py = -dy / norm, dx / norm  # unit normal
        ax.annotate(
            str(i + 1),
            (mx, my),
            xytext=(8 * px, 8 * py),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            bbox={"boxstyle": "circle,pad=0.15", "fc": "white", "ec": "0.5", "lw": 0.6},
        )

    lo = min(np.min(avg["baseline"]), np.min(avg["optimized"]))
    hi = max(np.max(peak["baseline"]), np.max(peak["optimized"]))
    ax.plot([lo, hi], [lo, hi], color="0.7", ls=":", lw=1)  # peak = avg
    ax.margins(0.12)

    ax.set_xlabel("average current (mA)")
    ax.set_ylabel("peak current (mA)")
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)

    # legend: colors first, then numbered models
    handles = [
        Line2D([], [], marker="o", ls="", color=COLORS["baseline"], label="baseline"),
        Line2D([], [], marker="o", ls="", color=COLORS["optimized"], label="optimized"),
    ] + [Line2D([], [], ls="", label=f"{i + 1}  {n}") for i, n in enumerate(names)]
    ax.legend(
        handles=handles,
        loc="lower right",
        frameon=True,
        fontsize=8,
        handletextpad=0.4,
        borderpad=0.6,
    )
