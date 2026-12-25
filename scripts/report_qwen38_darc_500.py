#!/usr/bin/env python3
"""Build the Qwen3 controller comparison figures from saved 500-task replay tables."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"
TABLES = RESULTS / "darc_qwen38_fulltree_value_500/tables"
FIGURES = RESULTS / "darc_qwen38_matched_500/figures"
REFERENCE_CAPS = (1_917_049, 7_200_878)
FIXED = "Fixed CP3"
DIRECT = "Qwen3.8 Direct Solve"
METHODS = {
    "Qwen3 No Anchor": ("Qwen3 No Anchor", "#007d72", "o", "-"),
    "Qwen3 CP3 Anchor": ("Qwen3 CP3 Anchor", "#326ab1", "^", "--"),
    FIXED: ("Fixed CP3", "#596579", "s", ":"),
    DIRECT: ("Direct Solve", "#ac5609", "D", "-"),
    "Full-Tree Value Learning · attention": ("Full-Tree Value + attention", "#7547a2", "P", "-"),
    "Full-Tree Value Learning · mean pooling": ("Full-Tree Value + mean pooling", "#a06b86", "X", "--"),
    "Selective CP3 Value Learning": ("Selective CP3 Value", "#a85751", "v", "-."),
}


def read_csv(filename):
    with (TABLES / filename).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, stem):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.jpg", dpi=150, pil_kwargs={"quality": 90, "optimize": True})
    fig.savefig(FIGURES / f"{stem}.pdf")
    plt.close(fig)


def axes_style(ax, grid):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a8b6c4")
    ax.grid(axis=grid, color="#e1e8ee", linewidth=0.65)
    ax.set_axisbelow(True)


def accuracy_cost():
    curves = {name: [] for name in METHODS}
    for row in read_csv("accuracy_cost.csv"):
        name = row["policy"]
        if row["budget_basis"] == "teacher" and name in curves and row["budget_feasible_all_seeds"] == "True":
            curves[name].append(row)
    for name, points in curves.items():
        expect = 4 if name == DIRECT else 6
        if len(points) != expect or len({int(row["budget_tokens"]) for row in points}) != expect:
            raise ValueError(f"Incomplete budget sweep for {name}")
        points.sort(key=lambda row: int(row["budget_tokens"]))

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.15), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.27, top=0.80, wspace=0.14)
    fig.suptitle("Qwen3 controllers on the matched 500-task cohort", weight="bold", fontsize=16, y=0.96)
    fig.text(
        0.5,
        0.885,
        "Five held-out folds · Mean over three seeds · Tokens summed across 500 tasks",
        ha="center",
        fontsize=9.5,
        color="#47566b",
    )
    for ax, (metric, title, limits) in zip(
        axes,
        [
            ("teacher_tokens", "(a) Teacher tokens", (-0.04, 2.94)),
            ("total_tokens", "(b) Student + Teacher tokens", (1.22, 4.24)),
        ],
        strict=True,
    ):
        axes_style(ax, "both")
        ax.axvline(REFERENCE_CAPS[0] / 1e6, color="#ac5609", linewidth=1.0, linestyle=":", alpha=0.48)
        for name, (label, color, mark, line) in METHODS.items():
            coords = list(
                dict.fromkeys((float(row[metric]) / 1e6, float(row["accuracy_pct"])) for row in curves[name])
            )
            x, y = zip(*coords, strict=True)
            primary = name == "Qwen3 No Anchor"
            ax.plot(
                x,
                y,
                label=label,
                color=color,
                marker=mark,
                linestyle=line,
                linewidth=2.35 if primary else 1.35,
                markersize=6.0 if primary or name == DIRECT else 4.3,
                zorder=5 if primary else 4 if name == DIRECT else 3,
            )
        ax.set(title=title, xlabel="Actual tokens (millions)", xlim=limits, ylim=(38, 64))
        ax.title.set_fontweight("bold")
    axes[0].set_ylabel("Final accuracy (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
        ncol=3,
        fontsize=9.0,
        frameon=False,
        columnspacing=1.6,
    )
    save(fig, "04_darc_qwen3_accuracy_cost")


def paired_accuracy():
    rows = [row for row in read_csv("paired_intervals.csv") if row["budget_basis"] == "teacher"]
    names = [name for name in METHODS if name != FIXED]
    data = {}
    for row in rows:
        cap = int(row["budget_tokens"])
        a, b = row["policy_a"], row["policy_b"]
        if cap not in REFERENCE_CAPS or FIXED not in (a, b):
            continue
        name, sign = (b, -1) if a == FIXED else (a, 1)
        if name in names:
            delta = sign * float(row["accuracy_gain_pp"])
            low, high = sorted(sign * float(row[field]) for field in ("ci95_low_pp", "ci95_high_pp"))
            data[cap, name] = delta, low, high

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), sharey=True)
    fig.subplots_adjust(left=0.27, right=0.97, bottom=0.19, top=0.78, wspace=0.20)
    fig.suptitle("Accuracy difference versus Fixed CP3", weight="bold", fontsize=16, y=0.95)
    fig.text(
        0.5,
        0.865,
        "Paired 95% intervals on the same tasks · Positive favors the listed method",
        ha="center",
        fontsize=9.5,
        color="#47566b",
    )
    titles = ("(a) Cap of 1.917M Teacher tokens", "(b) Cap of 7.201M Teacher tokens")
    for ax, cap, title in zip(axes, REFERENCE_CAPS, titles, strict=True):
        axes_style(ax, "x")
        ax.axvline(0, color="#596579", linewidth=1, linestyle="--")
        for y, name in enumerate(names):
            delta, low, high = data[cap, name]
            ax.errorbar(
                delta,
                y,
                xerr=[[delta - low], [high - delta]],
                fmt=METHODS[name][2],
                color=METHODS[name][1],
                markersize=5,
                capsize=3,
                linewidth=1.4,
            )
        ax.set(
            title=title,
            xlabel="Accuracy difference (percentage points)",
            xlim=(-14.5, 8.0),
            ylim=(len(names) - 0.45, -0.55),
        )
        ax.title.set_fontweight("bold")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(names)), [METHODS[name][0] for name in names])
    save(fig, "05_darc_qwen3_paired_vs_cp3")


if __name__ == "__main__":
    accuracy_cost()
    paired_accuracy()
