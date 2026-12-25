#!/usr/bin/env python3
"""Create paper-ready figures for the 297-task Qwen3.8 benchmark update."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "darc_qwen38_paper_baselines"
FULLTREE_RESULT = ROOT / "results" / "darc_qwen38_fulltree_297"
FIGURES = RESULT / "figures"
SEQUENCES = ("SSS", "VSS", "SVS", "SSV", "VVS", "VSV", "SVV", "VVV")

COLORS = {
    "navy": "#173F5F",
    "blue": "#2878B5",
    "cyan": "#45A9BF",
    "orange": "#F28E2B",
    "red": "#D1495B",
    "green": "#2A9D8F",
    "gray": "#A7B0B8",
    "light": "#E8EDF2",
    "purple": "#7656A6",
}


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _save(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.png", dpi=260, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(
        FIGURES / f"{stem}.jpg",
        dpi=120,
        bbox_inches="tight",
        facecolor="white",
        pil_kwargs={"quality": 72, "optimize": True, "progressive": True},
    )
    plt.close(fig)


def _load_full8() -> tuple[list[dict[str, str]], dict[tuple[str, str], dict[str, str]]]:
    config = yaml.safe_load(
        (ROOT / "configs" / "darc_qwen38_paper_baselines.yaml").read_text()
    )
    oracle: dict[str, dict[str, str]] = {}
    trajectory: dict[tuple[str, str], dict[str, str]] = {}
    for value in config["data"]["full8_roots"]:
        source = ROOT / value
        for row in _csv(source / "tables" / "task_oracle_comparison.csv"):
            if row["task_key"] in oracle:
                raise ValueError(f"Duplicate Full-8 task: {row['task_key']}")
            oracle[row["task_key"]] = row
        for row in _csv(source / "tables" / "trajectory_comparison.csv"):
            key = (row["task_key"], row["sequence"])
            if key in trajectory:
                raise ValueError(f"Duplicate trajectory: {key}")
            trajectory[key] = row
    if len(oracle) != 297 or len(trajectory) != 297 * 8:
        raise ValueError(f"Expected 297/2376 rows, got {len(oracle)}/{len(trajectory)}")
    return list(oracle.values()), trajectory


def dataset_overview() -> None:
    oracle, trajectory = _load_full8()
    datasets = ["bigcodebench", "humaneval", "livecodebench"]
    display = ["BigCodeBench", "HumanEval", "LiveCodeBench"]
    counts = [sum(row["dataset"] == dataset for row in oracle) for dataset in datasets]

    solvability = Counter()
    for row in oracle:
        key = row["task_key"]
        outcome = {
            sequence: int(trajectory[(key, sequence)]["new_qwen38_passed"])
            for sequence in SEQUENCES
        }
        if outcome["SSS"]:
            solvability["No Teacher\nneeded"] += 1
        elif any(outcome[value] for value in ("VSS", "SVS", "SSV")):
            solvability["Single-Verify\nsolvable"] += 1
        elif any(outcome[value] for value in ("VVS", "VSV", "SVV", "VVV")):
            solvability["Requires\nMulti-Verify"] += 1
        else:
            solvability["Unsolved"] += 1

    old = []
    new = []
    for dataset in (*datasets, "all"):
        selected = oracle if dataset == "all" else [r for r in oracle if r["dataset"] == dataset]
        old.append(100 * sum(int(r["old_oracle_passed"]) for r in selected) / len(selected))
        new.append(100 * sum(int(r["new_oracle_passed"]) for r in selected) / len(selected))

    checkpoint = []
    for cp in range(3):
        helpful = harmful = no_change = 0
        for row in oracle:
            key = row["task_key"]
            for prefix_bits in __import__("itertools").product("SV", repeat=cp):
                for suffix_bits in __import__("itertools").product("SV", repeat=2 - cp):
                    prefix = "".join(prefix_bits)
                    suffix = "".join(suffix_bits)
                    skip = int(trajectory[(key, prefix + "S" + suffix)]["new_qwen38_passed"])
                    verify = int(trajectory[(key, prefix + "V" + suffix)]["new_qwen38_passed"])
                    helpful += verify > skip
                    harmful += verify < skip
                    no_change += verify == skip
        total = helpful + harmful + no_change
        checkpoint.append((100 * helpful / total, 100 * harmful / total, 100 * no_change / total))

    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    fig.suptitle("Qwen3.8 Full-8 benchmark: 297 valid training tasks", fontsize=16, weight="bold")

    ax = axes[0, 0]
    bars = ax.barh(display, counts, color=[COLORS["navy"], COLORS["blue"], COLORS["cyan"]])
    ax.invert_yaxis()
    ax.set_title("a  Dataset composition")
    ax.set_xlabel("Tasks")
    ax.bar_label(bars, padding=4, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[0, 1]
    labels = list(solvability)
    values = [solvability[label] for label in labels]
    bars = ax.bar(labels, values, color=[COLORS["green"], COLORS["blue"], COLORS["orange"], COLORS["gray"]])
    ax.set_title("b  Best observed intervention requirement")
    ax.set_ylabel("Tasks")
    ax.bar_label(bars, padding=3, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1, 0]
    x = np.arange(4)
    width = 0.36
    ax.bar(x - width / 2, old, width, label="Qwen2.5 Teacher", color=COLORS["gray"])
    bars = ax.bar(x + width / 2, new, width, label="Qwen3.8 Teacher", color=COLORS["blue"])
    ax.set_xticks(x, [*display, "Overall"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Offline-oracle accuracy (%)")
    ax.set_title("c  Teacher upgrade raises the observed ceiling")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1, 1]
    checkpoint_array = np.asarray(checkpoint)
    x = np.arange(3)
    ax.bar(x, checkpoint_array[:, 0], label="Helpful", color=COLORS["green"])
    ax.bar(x, checkpoint_array[:, 1], bottom=checkpoint_array[:, 0], label="Harmful", color=COLORS["red"])
    ax.bar(
        x,
        checkpoint_array[:, 2],
        bottom=checkpoint_array[:, 0] + checkpoint_array[:, 1],
        label="No-change",
        color=COLORS["light"],
    )
    for index, (helpful, harmful, _no_change) in enumerate(checkpoint):
        ax.text(index, helpful / 2, f"H {helpful:.1f}%", ha="center", va="center", fontsize=8)
        ax.text(index, helpful + harmful / 2, f"D {harmful:.1f}%", ha="center", va="center", fontsize=8)
    ax.set_xticks(x, ["CP1", "CP2", "CP3"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Context-matched effects (%)")
    ax.set_title("d  CP3 has the safest local intervention profile")
    ax.legend(
        frameon=False,
        ncol=3,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
    )
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.2, w_pad=2.0)
    _save(fig, "qwen38_297_dataset_overview")


def model_comparison() -> None:
    rows = _csv(RESULT / "tables" / "budget_summary.csv")
    fulltree = _csv(FULLTREE_RESULT / "tables" / "cv_summary.csv")
    learned = {
        "SeVRA LR": "SeVRA-style Recoverability LR",
        "LatentGate": "LatentGate-style Semantic Probe",
        "EvoRoute TS": "EvoRoute-style Experience TS",
        "VOI cost-normalized": "VOI · cost-normalized",
        "VOI budget-penalized": "VOI · budget-penalized",
    }

    def select(policy: str, budget: float) -> dict[str, str]:
        return next(
            row
            for row in rows
            if row["policy"] == policy and float(row["budget_fraction"]) == budget
        )

    def select_fulltree(policy: str, budget: float) -> dict[str, str]:
        return next(
            row
            for row in fulltree
            if row["policy"] == policy and float(row["budget_fraction"]) == budget
        )

    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.suptitle("Matched 297-task OOF comparison", fontsize=16, weight="bold")

    ax = axes[0]
    palette = [COLORS["gray"], COLORS["purple"], COLORS["cyan"], COLORS["orange"], COLORS["blue"]]
    for (short, policy), color in zip(learned.items(), palette, strict=True):
        selected = [select(policy, budget) for budget in (0.0, 0.25, 0.5, 0.75, 1.0)]
        ax.plot(
            [float(row["teacher_tokens_mean"]) / 1e6 for row in selected],
            [100 * float(row["accuracy"]) for row in selected],
            marker="o",
            linewidth=1.7,
            markersize=4.5,
            color=color,
            alpha=0.82,
            label=short,
        )
    for policy, label, color, marker, style in (
        (
            "DARC Full-Tree · CP3 anchor",
            "DARC Full-Tree · CP3 anchor",
            "#111827",
            "*",
            "-",
        ),
        (
            "DARC Full-Tree · no anchor",
            "DARC Full-Tree · no anchor",
            COLORS["red"],
            "P",
            "--",
        ),
    ):
        selected = [
            select_fulltree(policy, budget)
            for budget in (0.0, 0.25, 0.5, 0.75, 1.0)
        ]
        ax.plot(
            [float(row["teacher_tokens_mean"]) / 1e6 for row in selected],
            [100 * float(row["accuracy_mean"]) for row in selected],
            marker=marker,
            linestyle=style,
            linewidth=2.8,
            markersize=8,
            color=color,
            label=label,
            zorder=5,
        )
    for policy, label, color, marker in (
        ("Fixed SSV", "Fixed SSV (CP3)", COLORS["green"], "s"),
        ("Fixed SVV", "Fixed SVV", COLORS["navy"], "D"),
    ):
        unique: dict[tuple[float, float], dict[str, str]] = {}
        for budget in (0.0, 0.25, 0.5, 0.75, 1.0):
            row = select(policy, budget)
            unique[(float(row["teacher_tokens_mean"]), float(row["accuracy"]))] = row
        selected = sorted(unique.values(), key=lambda row: float(row["teacher_tokens_mean"]))
        ax.plot(
            [float(row["teacher_tokens_mean"]) / 1e6 for row in selected],
            [100 * float(row["accuracy"]) for row in selected],
            marker=marker,
            linewidth=3.0,
            markersize=7,
            color=color,
            label=label,
        )
    oracle = select("Diagnostic offline oracle", 0.25)
    ax.scatter(
        float(oracle["teacher_tokens_mean"]) / 1e6,
        100 * float(oracle["accuracy"]),
        marker="*",
        s=210,
        color=COLORS["red"],
        edgecolor="white",
        linewidth=0.8,
        zorder=6,
        label="Offline oracle (diagnostic)",
    )
    ax.annotate(
        "Oracle gap",
        (float(oracle["teacher_tokens_mean"]) / 1e6, 100 * float(oracle["accuracy"])),
        xytext=(1.0, 74.5),
        arrowprops={"arrowstyle": "->", "color": COLORS["red"]},
        color=COLORS["red"],
        weight="bold",
    )
    ax.set_xlabel("Actual Teacher tokens (millions)")
    ax.set_ylabel("Final accuracy (%)")
    ax.set_title("a  Accuracy–token frontier")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False, fontsize=7.2, ncol=2, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    budgets = (0.25, 0.5, 0.75, 1.0)
    best_previous = []
    best_darc = []
    best_fixed = []
    for budget in budgets:
        candidates = [select(policy, budget) for policy in learned.values()]
        best = max(candidates, key=lambda row: float(row["accuracy"]))
        darc_candidates = [
            select_fulltree("DARC Full-Tree · CP3 anchor", budget),
            select_fulltree("DARC Full-Tree · no anchor", budget),
        ]
        darc = max(darc_candidates, key=lambda row: float(row["accuracy_mean"]))
        fixed_candidates = [select("Fixed SSV", budget), select("Fixed SVV", budget)]
        fixed = max(fixed_candidates, key=lambda row: float(row["accuracy"]))
        best_previous.append(100 * float(best["accuracy"]))
        best_darc.append(100 * float(darc["accuracy_mean"]))
        best_fixed.append(100 * float(fixed["accuracy"]))
    x = np.arange(len(budgets))
    width = 0.26
    previous_bars = ax.bar(
        x - width,
        best_previous,
        width,
        color=COLORS["gray"],
        label="Best prior learned",
    )
    darc_bars = ax.bar(
        x,
        best_darc,
        width,
        color="#111827",
        label="DARC Full-Tree",
    )
    fixed_bars = ax.bar(
        x + width,
        best_fixed,
        width,
        color=COLORS["green"],
        label="Best fixed policy",
    )
    ax.set_xticks(x, ["25%", "50%", "75%", "100%"])
    ax.set_ylim(30, 69)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Global VVV-token budget")
    ax.set_title("b  DARC leads learned policies; fixed SVV remains strongest")
    ax.bar_label(previous_bars, fmt="%.1f", padding=2, fontsize=7)
    ax.bar_label(darc_bars, fmt="%.1f", padding=2, fontsize=7, weight="bold")
    ax.bar_label(fixed_bars, fmt="%.1f", padding=2, fontsize=8)
    for index, (darc_value, fixed_value) in enumerate(zip(best_darc, best_fixed, strict=True)):
        ax.text(
            index,
            32.0,
            f"Δ {darc_value - fixed_value:+.1f} pp",
            ha="center",
            fontsize=8,
            color=COLORS["red"],
            weight="bold",
        )
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.4)
    _save(fig, "paper_baselines_model_comparison_darc297")


def matched_darc_comparison() -> None:
    current = _csv(RESULT / "tables" / "budget_summary.csv")
    fulltree = _csv(FULLTREE_RESULT / "tables" / "cv_summary.csv")

    def current_value(policy: str) -> float:
        row = next(
            row
            for row in current
            if row["policy"] == policy and float(row["budget_fraction"]) == 1.0
        )
        return 100 * float(row["accuracy"])

    def fulltree_row(policy: str) -> dict[str, str]:
        return next(
            row
            for row in fulltree
            if row["policy"] == policy and float(row["budget_fraction"]) == 1.0
        )

    def fulltree_value(policy: str, field: str) -> float:
        row = fulltree_row(policy)
        return float(row[field])

    def current_row(policy: str) -> dict[str, str]:
        row = next(
            row
            for row in current
            if row["policy"] == policy and float(row["budget_fraction"]) == 1.0
        )
        return row

    labels = [
        "SSS",
        "Best prior\nlearned",
        "DARC\nno anchor",
        "DARC\nCP3 anchor",
        "Fixed\nCP3",
        "Fixed\nSVV",
        "Oracle",
    ]
    accuracy = [
        current_value("Fixed SSS"),
        current_value("LatentGate-style Semantic Probe"),
        100 * fulltree_value("DARC Full-Tree · no anchor", "accuracy_mean"),
        100 * fulltree_value("DARC Full-Tree · CP3 anchor", "accuracy_mean"),
        current_value("Fixed SSV"),
        current_value("Fixed SVV"),
        current_value("Diagnostic offline oracle"),
    ]
    tokens = [
        0.0,
        float(current_row("LatentGate-style Semantic Probe")["teacher_tokens_mean"]) / 1e6,
        fulltree_value("DARC Full-Tree · no anchor", "teacher_tokens_mean") / 1e6,
        fulltree_value("DARC Full-Tree · CP3 anchor", "teacher_tokens_mean") / 1e6,
        float(current_row("Fixed SSV")["teacher_tokens_mean"]) / 1e6,
        float(current_row("Fixed SVV")["teacher_tokens_mean"]) / 1e6,
        float(current_row("Diagnostic offline oracle")["teacher_tokens_mean"]) / 1e6,
    ]

    colors = [
        COLORS["gray"],
        COLORS["blue"],
        COLORS["red"],
        "#111827",
        COLORS["green"],
        COLORS["navy"],
        COLORS["orange"],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    fig.suptitle("Matched 297-task OOF: DARC accuracy and Teacher cost", fontsize=15, weight="bold")
    bars = axes[0].bar(labels, accuracy, color=colors)
    axes[0].bar_label(bars, fmt="%.1f", padding=3, fontsize=8, weight="bold")
    axes[0].set_ylim(30, 78)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("a  Final correctness")
    bars = axes[1].bar(labels, tokens, color=colors)
    axes[1].bar_label(bars, fmt="%.2fM", padding=3, fontsize=8, weight="bold")
    axes[1].set_ylim(0, 4.6)
    axes[1].set_ylabel("Actual Teacher tokens (millions)")
    axes[1].set_title("b  Actual verification cost")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].text(
        0.02,
        0.97,
        "DARC CP3 anchor: best learned accuracy",
        transform=axes[0].transAxes,
        va="top",
        fontsize=9,
        color="#111827",
        weight="bold",
    )
    axes[1].text(
        0.02,
        0.97,
        "DARC saves 2.40M tokens vs best prior learned",
        transform=axes[1].transAxes,
        va="top",
        fontsize=9,
        color="#111827",
        weight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2.0)
    _save(fig, "darc_297_matched_comparison")


def main() -> None:
    dataset_overview()
    model_comparison()
    matched_darc_comparison()
    print(f"Created report figures in {FIGURES}")


if __name__ == "__main__":
    main()

