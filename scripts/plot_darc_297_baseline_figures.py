#!/usr/bin/env python3
"""Create compact JPEG figures comparing DARC against matched 297-task baselines."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASELINE_CSV = ROOT / "results/darc_qwen38_paper_baselines/tables/budget_summary.csv"
DARC_CSV = ROOT / "results/darc_qwen38_fulltree_297/tables/cv_summary.csv"
OUTPUT = ROOT / "results/darc_qwen38_fulltree_297/figures/report_jpg"

COLORS = {
    "prior": "#9AA5B1",
    "prior_blue": "#4C8BBF",
    "darc": "#111827",
    "darc_alt": "#D1495B",
    "fixed": "#2A9D8F",
    "fixed_dark": "#194B6A",
    "helpful": "#2A9D8F",
    "harmful": "#D1495B",
    "no_change": "#DDE3E9",
}

PRIOR_POLICIES = {
    "SeVRA": "SeVRA-style Recoverability LR",
    "LatentGate": "LatentGate-style Semantic Probe",
    "EvoRoute": "EvoRoute-style Experience TS",
    "VOI cost": "VOI · cost-normalized",
    "VOI budget": "VOI · budget-penalized",
}
DARC_POLICIES = {
    "DARC no anchor": "DARC Full-Tree · no anchor",
    "DARC CP3 anchor": "DARC Full-Tree · CP3 anchor",
}


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


BASELINE_ROWS = _read(BASELINE_CSV)
DARC_ROWS = _read(DARC_CSV)


def _baseline(policy: str, budget: float) -> dict[str, str]:
    return next(
        row
        for row in BASELINE_ROWS
        if row["policy"] == policy and float(row["budget_fraction"]) == budget
    )


def _darc(policy: str, budget: float) -> dict[str, str]:
    return next(
        row
        for row in DARC_ROWS
        if row["policy"] == policy and float(row["budget_fraction"]) == budget
    )


def _save(fig: plt.Figure, name: str, *, output: Path = OUTPUT) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output / f"{name}.jpg",
        dpi=135,
        bbox_inches="tight",
        facecolor="white",
        pil_kwargs={"quality": 76, "optimize": True, "progressive": True},
    )
    plt.close(fig)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#20262E",
            "xtick.color": "#20262E",
            "ytick.color": "#20262E",
        }
    )


def accuracy_full_budget() -> None:
    labels = [*PRIOR_POLICIES, *DARC_POLICIES, "Fixed CP3", "Fixed SVV"]
    values: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    for label in labels:
        if label in PRIOR_POLICIES:
            row = _baseline(PRIOR_POLICIES[label], 1.0)
            value = 100 * float(row["accuracy"])
            low = 100 * float(row["accuracy_ci_low"])
            high = 100 * float(row["accuracy_ci_high"])
        elif label in DARC_POLICIES:
            row = _darc(DARC_POLICIES[label], 1.0)
            value = 100 * float(row["accuracy_mean"])
            low = 100 * float(row["accuracy_ci95_low"])
            high = 100 * float(row["accuracy_ci95_high"])
        else:
            policy = "Fixed SSV" if label == "Fixed CP3" else "Fixed SVV"
            row = _baseline(policy, 1.0)
            value = 100 * float(row["accuracy"])
            low = 100 * float(row["accuracy_ci_low"])
            high = 100 * float(row["accuracy_ci_high"])
        values.append(value)
        lows.append(value - low)
        highs.append(high - value)

    colors = [
        COLORS["prior"],
        COLORS["prior_blue"],
        COLORS["prior"],
        COLORS["prior"],
        COLORS["prior"],
        COLORS["darc_alt"],
        COLORS["darc"],
        COLORS["fixed"],
        COLORS["fixed_dark"],
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    positions = np.arange(len(labels))
    bars = ax.barh(
        positions,
        values,
        xerr=np.asarray([lows, highs]),
        color=colors,
        error_kw={"ecolor": "#4B5563", "capsize": 3, "elinewidth": 1},
    )
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(55, 69)
    ax.set_xlabel("Final accuracy (%)")
    ax.set_title("DARC is the strongest learned controller at full budget")
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            value + 0.12,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}%",
            va="center",
            fontsize=8,
            weight="bold" if abs(value - values[6]) < 1e-9 else "normal",
        )
    ax.axvline(values[6], color=COLORS["darc"], linewidth=1, alpha=0.35)
    ax.grid(axis="x", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, "01_accuracy_full_budget")


def accuracy_token_frontier() -> None:
    budgets = (0.0, 0.25, 0.5, 0.75, 1.0)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    policies = [
        ("SeVRA", "baseline", COLORS["prior"], "o", "-"),
        ("LatentGate", "baseline", COLORS["prior_blue"], "o", "-"),
        ("VOI budget", "baseline", "#F28E2B", "o", "-"),
        ("DARC no anchor", "darc", COLORS["darc_alt"], "P", "--"),
        ("DARC CP3 anchor", "darc", COLORS["darc"], "*", "-"),
        ("Fixed CP3", "fixed", COLORS["fixed"], "s", "-"),
        ("Fixed SVV", "fixed", COLORS["fixed_dark"], "D", "-"),
    ]
    for label, family, color, marker, style in policies:
        if family == "baseline":
            selected = [_baseline(PRIOR_POLICIES[label], budget) for budget in budgets]
            tokens = [float(row["teacher_tokens_mean"]) / 1e6 for row in selected]
            accuracy = [100 * float(row["accuracy"]) for row in selected]
            width = 1.6
        elif family == "darc":
            selected = [_darc(DARC_POLICIES[label], budget) for budget in budgets]
            tokens = [float(row["teacher_tokens_mean"]) / 1e6 for row in selected]
            accuracy = [100 * float(row["accuracy_mean"]) for row in selected]
            width = 2.8
        else:
            policy = "Fixed SSV" if label == "Fixed CP3" else "Fixed SVV"
            selected = [_baseline(policy, budget) for budget in budgets]
            unique = {
                (float(row["teacher_tokens_mean"]), float(row["accuracy"])): row
                for row in selected
            }
            selected = sorted(unique.values(), key=lambda row: float(row["teacher_tokens_mean"]))
            tokens = [float(row["teacher_tokens_mean"]) / 1e6 for row in selected]
            accuracy = [100 * float(row["accuracy"]) for row in selected]
            width = 2.5
        ax.plot(
            tokens,
            accuracy,
            color=color,
            marker=marker,
            linestyle=style,
            linewidth=width,
            markersize=7 if family != "darc" else 9,
            label=label,
        )
    ax.set_xlabel("Actual Teacher tokens (millions)")
    ax.set_ylabel("Final accuracy (%)")
    ax.set_title("Accuracy–token frontier: DARC reaches saturation near 1.6M tokens")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, "02_accuracy_token_frontier")


def cost_efficiency() -> None:
    labels = ["SeVRA", "LatentGate", "EvoRoute", "VOI budget", "DARC CP3", "Fixed CP3", "Fixed SVV"]
    rows: list[dict[str, str]] = [
        _baseline(PRIOR_POLICIES["SeVRA"], 1.0),
        _baseline(PRIOR_POLICIES["LatentGate"], 1.0),
        _baseline(PRIOR_POLICIES["EvoRoute"], 1.0),
        _baseline(PRIOR_POLICIES["VOI budget"], 1.0),
        _darc(DARC_POLICIES["DARC CP3 anchor"], 1.0),
        _baseline("Fixed SSV", 1.0),
        _baseline("Fixed SVV", 1.0),
    ]
    accuracy = [
        100 * float(row["accuracy_mean"] if "accuracy_mean" in row else row["accuracy"])
        for row in rows
    ]
    tokens = [float(row["teacher_tokens_mean"]) / 1e6 for row in rows]
    baseline_accuracy = 34.3434343434
    efficiency = [
        (value - baseline_accuracy) / token if token > 0 else 0.0
        for value, token in zip(accuracy, tokens, strict=True)
    ]
    colors = [
        COLORS["prior"],
        COLORS["prior_blue"],
        COLORS["prior"],
        "#F28E2B",
        COLORS["darc"],
        COLORS["fixed"],
        COLORS["fixed_dark"],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    x = np.arange(len(labels))
    bars = axes[0].bar(x, tokens, color=colors)
    axes[0].bar_label(bars, labels=[f"{value:.2f}M" for value in tokens], padding=3, fontsize=8)
    axes[0].set_xticks(x, labels, rotation=28, ha="right")
    axes[0].set_ylabel("Actual Teacher tokens (millions)")
    axes[0].set_title("a  Full-budget verification cost")
    bars = axes[1].bar(x, efficiency, color=colors)
    axes[1].bar_label(bars, labels=[f"{value:.1f}" for value in efficiency], padding=3, fontsize=8)
    axes[1].set_xticks(x, labels, rotation=28, ha="right")
    axes[1].set_ylabel("Accuracy gain over SSS (pp) per 1M tokens")
    axes[1].set_title("b  Token efficiency")
    for ax in axes:
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("DARC is substantially more token-efficient than prior learned controllers", weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, "03_cost_efficiency")


def intervention_quality() -> None:
    labels = ["SeVRA", "LatentGate", "EvoRoute", "VOI budget", "DARC CP3", "Fixed CP3", "Fixed SVV"]
    rows: list[dict[str, str]] = [
        _baseline(PRIOR_POLICIES["SeVRA"], 1.0),
        _baseline(PRIOR_POLICIES["LatentGate"], 1.0),
        _baseline(PRIOR_POLICIES["EvoRoute"], 1.0),
        _baseline(PRIOR_POLICIES["VOI budget"], 1.0),
        _darc(DARC_POLICIES["DARC CP3 anchor"], 1.0),
        _baseline("Fixed SSV", 1.0),
        _baseline("Fixed SVV", 1.0),
    ]
    helpful = np.asarray([float(row["helpful_calls_mean"]) for row in rows])
    harmful = np.asarray([float(row["harmful_calls_mean"]) for row in rows])
    no_change = np.asarray([float(row["no_change_calls_mean"]) for row in rows])
    calls = helpful + harmful + no_change
    helpful_rate = 100 * helpful / calls
    harmful_rate = 100 * harmful / calls
    no_change_rate = 100 * no_change / calls
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11.2, 5.0))
    ax.bar(x, helpful_rate, color=COLORS["helpful"], label="Helpful")
    ax.bar(x, harmful_rate, bottom=helpful_rate, color=COLORS["harmful"], label="Harmful")
    ax.bar(
        x,
        no_change_rate,
        bottom=helpful_rate + harmful_rate,
        color=COLORS["no_change"],
        label="No-change",
    )
    for index, (h_rate, d_rate, total) in enumerate(
        zip(helpful_rate, harmful_rate, calls, strict=True)
    ):
        ax.text(index, h_rate / 2, f"H {h_rate:.1f}%", ha="center", va="center", fontsize=8)
        if d_rate >= 1.0:
            ax.text(
                index,
                h_rate + d_rate / 2,
                f"D {d_rate:.1f}%",
                ha="center",
                va="center",
                fontsize=7,
            )
        ax.text(index, 102, f"{total:.0f} calls", ha="center", fontsize=8, weight="bold")
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Share of verification calls (%)")
    fig.suptitle(
        "Intervention quality: DARC sharply reduces harmful and wasted calls",
        weight="bold",
    )
    ax.legend(
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save(fig, "04_intervention_quality")


ACCENT = "#087F78"
INK = "#142739"
MUTED = "#697D90"
LOSS = "#A6503D"


def _finish_axis(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E3EAF0")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#BDC9D4")
    ax.tick_params(axis="y", length=0)


def learned_full_budget() -> None:
    """Accuracy intervals and actual spend in separate, aligned columns."""
    selection = [
        ("DARC Full-Tree", _darc(DARC_POLICIES["DARC CP3 anchor"], 1.0), True),
        *[
            (label, _baseline(policy, 1.0), False)
            for label, policy in PRIOR_POLICIES.items()
        ],
    ]
    selection.sort(
        key=lambda item: float(item[1]["accuracy_mean" if item[2] else "accuracy"]),
        reverse=True,
    )
    fig, (accuracy, cost) = plt.subplots(
        1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.35, 1]},
        layout="constrained",
    )
    fig.suptitle("DARC leads learned baselines in accuracy and token efficiency",
                 color=INK, fontsize=16, weight="bold")
    for position, (label, row, is_darc) in enumerate(selection):
        mean_key = "accuracy_mean" if is_darc else "accuracy"
        low_key = "accuracy_ci95_low" if is_darc else "accuracy_ci_low"
        high_key = "accuracy_ci95_high" if is_darc else "accuracy_ci_high"
        mean, low, high = (100 * float(row[key]) for key in (mean_key, low_key, high_key))
        tokens = float(row["teacher_tokens_mean"]) / 1e6
        color = ACCENT if is_darc else MUTED
        weight = "bold" if is_darc else "normal"
        if is_darc:
            for ax in (accuracy, cost):
                ax.axhspan(position - 0.39, position + 0.39, color="#E7F5F3", zorder=0)
        accuracy.errorbar(mean, position, xerr=[[mean - low], [high - mean]],
                          fmt="D" if is_darc else "o", color=color, capsize=3,
                          elinewidth=1.4, markersize=6, zorder=3)
        accuracy.text(71, position, f"{mean:.2f}%", va="center", color=color, weight=weight)
        cost.barh(position, tokens, height=0.44, color=color, alpha=1 if is_darc else 0.66)
        cost.text(tokens + 0.09, position, f"{tokens:.2f}M", va="center", color=color, weight=weight)
    accuracy.set_yticks(range(len(selection)), [label for label, _, _ in selection])
    cost.set_yticks(range(len(selection)), [])
    accuracy.get_yticklabels()[0].set_color(ACCENT)
    accuracy.get_yticklabels()[0].set_fontweight("bold")
    for ax in (accuracy, cost):
        ax.set_ylim(len(selection) - 0.45, -0.55)
        _finish_axis(ax)
    accuracy.set(xlim=(53, 75.6), xticks=[55, 60, 65, 70],
                 xlabel="Final accuracy (%)", title="Accuracy and 95% task-bootstrap CI")
    cost.set(xlim=(0, 5), xlabel="Actual Teacher tokens (millions)", title="Verification spend")
    _save(fig, "05_darc_vs_learned_full_budget")


def learned_budget_deltas() -> None:
    """Compare against the highest-accuracy paper baseline at each budget."""
    budgets = (0.25, 0.50, 0.75, 1.0)
    labels = []
    gains = []
    savings = []
    for budget in budgets:
        best = max(
            ((name, _baseline(method, budget)) for name, method in PRIOR_POLICIES.items()),
            key=lambda item: (float(item[1]["accuracy"]), -float(item[1]["teacher_tokens_mean"])),
        )
        baseline_name, baseline_row = best
        darc_row = _darc(DARC_POLICIES["DARC CP3 anchor"], budget)
        labels.append(f"{budget:.0%} budget  /  {baseline_name}")
        gains.append(100 * (float(darc_row["accuracy_mean"]) - float(baseline_row["accuracy"])))
        savings.append(100 * (1 - float(darc_row["teacher_tokens_mean"]) /
                              float(baseline_row["teacher_tokens_mean"])))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    fig.suptitle("DARC versus the strongest learned baseline at each budget",
                 color=INK, fontsize=15, weight="bold")
    for ax, values, title, bounds, padding, suffix in (
        (axes[0], gains, "Final accuracy gain", (0, 7.5), 0.12, " pp"),
        (axes[1], savings, "Teacher tokens saved", (-20, 75), 1.5, "%"),
    ):
        _finish_axis(ax)
        ax.axvline(0, color="#BDC9D4", linewidth=1)
        for pos, value in enumerate(values):
            color = ACCENT if value >= 0 else LOSS
            ax.barh(pos, value, color=color, height=0.48)
            ax.text(value + (padding if value >= 0 else -padding), pos,
                    f"{value:+.2f}{suffix}" if suffix == " pp" else f"{value:+.1f}{suffix}",
                    va="center", ha="left" if value >= 0 else "right",
                    color=color, weight="bold")
        ax.set(xlim=bounds, ylim=(3.55, -0.55), title=title)
    axes[0].set_yticks(range(4), labels)
    axes[1].set_yticks(range(4), [])
    _save(fig, "06_darc_matched_budget_deltas")


def full8_counterfactual_coverage(
    task_rows: list[dict[str, str]],
    paths: dict[tuple[str, str], dict[str, str]],
) -> None:
    """Show what a full branch tree measures using matched CP1 contrasts."""
    suffixes = ("SS", "SV", "VS", "VV")
    deltas = np.asarray([
        [
            int(paths[(row["task_key"], "V" + suffix)]["new_qwen38_passed"])
            - int(paths[(row["task_key"], "S" + suffix)]["new_qwen38_passed"])
            for suffix in suffixes
        ]
        for row in task_rows
    ])
    net = deltas.mean(axis=0) * 100
    helpful = (deltas > 0).sum(axis=0)
    harmful = (deltas < 0).sum(axis=0)
    changed = int(np.count_nonzero(deltas.max(axis=1) != deltas.min(axis=1)))
    flipped = int(np.count_nonzero((deltas.min(axis=1) < 0) & (deltas.max(axis=1) > 0)))

    fig, (tree, effects) = plt.subplots(
        1, 2, figsize=(12.3, 4.3), gridspec_kw={"width_ratios": [1.1, 1]},
        layout="constrained",
    )
    fig.suptitle("Full-8 data measures how downstream choices change verification value",
                 color=INK, fontsize=15, weight="bold")
    fig.supxlabel(
        f"{len(task_rows)} tasks  •  {changed} change CP1 effect across suffixes  "
        f"•  {flipped} flip between helpful and harmful",
        color=INK, fontsize=11,
    )
    tree.set_title("Shared-prefix tree per task", loc="left", pad=12, color=INK)
    tree.axis("off")
    tree.set(xlim=(-0.40, 3.36), ylim=(-1, 7.88))
    levels = (
        ("",),
        ("S", "V"),
        ("SS", "SV", "VS", "VV"),
        ("SSS", "SSV", "SVS", "SVV", "VSS", "VSV", "VVS", "VVV"),
    )
    nodes = {
        prefix: (len(prefix), (i + 0.5) * 8 / len(layer) - 0.5)
        for layer in levels for i, prefix in enumerate(layer)
    }
    for prefix, (x, y) in nodes.items():
        if prefix:
            px, py = nodes[prefix[:-1]]
            tree.plot([px, x], [py, y], color=ACCENT if prefix[-1] == "V" else "#A8BAC9",
                      linewidth=1.4, zorder=0)
        tree.text(x, y, prefix or "Start", va="center", ha="center", zorder=2,
                  weight="bold" if len(prefix) < 3 else "normal", color=INK,
                  bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": "#C6D2DE"})
    for x, label in enumerate(("CP1", "CP2", "CP3", "Final outcome")):
        tree.text(x, 7.75, label, ha="center", va="top", color=MUTED, fontsize=9)
    tree.text(1.5, -0.77, "S = Skip     V = Verify", ha="center", color=MUTED, fontsize=9)
    tree.text(-0.25, 6.8, "7 states", color=MUTED, fontsize=9)
    effects.set_title("Effect of verifying CP1 by later actions", loc="left", pad=12, color=INK)
    _finish_axis(effects)
    effects.axvline(0, color="#BDC9D4", linewidth=1)
    for pos, (value, h, d) in enumerate(zip(net, helpful, harmful, strict=True)):
        color = ACCENT if value > 0 else LOSS if value < 0 else MUTED
        effects.barh(pos, value, height=0.46, color=color)
        if value == 0:
            effects.plot(0, pos, "o", color=color, markersize=4)
        effects.text(17.35, pos, f"{value:+.2f}" if value else "0.00", va="center",
                     color=color, weight="bold")
        effects.text(23.2, pos, f"{h}H / {d}D", va="center", color=MUTED, fontsize=9)
    effects.set(xlim=(-5, 32.2), ylim=(3.55, -0.55), xticks=[-5, 0, 5, 10, 15],
                xlabel="Net final-accuracy effect (percentage points)")
    effects.set_yticks(range(4), [f"CP2/CP3 = {suffix}" for suffix in suffixes])
    _save(fig, "07_full8_counterfactual_coverage")


def full8_inventory(
    task_rows: list[dict[str, str]],
    paths: dict[tuple[str, str], dict[str, str]],
) -> None:
    datasets = Counter(row["dataset"] for row in task_rows)
    solvability: Counter[str] = Counter()
    for row in task_rows:
        outcomes = {
            sequence: int(paths[(row["task_key"], sequence)]["new_qwen38_passed"])
            for sequence in ("SSS", "VSS", "SVS", "SSV", "VVS", "VSV", "SVV", "VVV")
        }
        if outcomes["SSS"]:
            solvability["Skip all succeeds"] += 1
        elif any(outcomes[name] for name in ("VSS", "SVS", "SSV")):
            solvability["One Verify suffices"] += 1
        elif any(outcomes.values()):
            solvability["Multiple Verifies required"] += 1
        else:
            solvability["All eight paths fail"] += 1

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.55), layout="constrained")
    fig.suptitle(
        f"{len(task_rows)} tasks  •  {7 * len(task_rows):,} decision states  •  {len(paths):,} trajectories",
        color=INK, fontsize=15, weight="bold",
    )
    display = {"bigcodebench": "BigCodeBench", "humaneval": "HumanEval", "livecodebench": "LiveCodeBench"}
    counts = datasets.most_common()
    outcome_order = (
        "Skip all succeeds", "One Verify suffices", "Multiple Verifies required", "All eight paths fail"
    )
    for ax, labels, values, colors, title, limit in (
        (axes[0], [display[key] for key, _ in counts], [v for _, v in counts],
         [MUTED] * len(counts), "Benchmark coverage", 218),
        (axes[1], list(outcome_order), [solvability[key] for key in outcome_order],
         [MUTED, ACCENT, "#1A6057", "#A6B3BE"], "Minimum intervention for success", 123),
    ):
        positions = range(len(labels))
        bars = ax.barh(positions, values, color=colors, height=0.45)
        ax.bar_label(bars, padding=5, weight="bold", color=INK)
        ax.set_yticks(positions, labels)
        _finish_axis(ax)
        ax.set(xlim=(0, limit), ylim=(len(labels) - 0.48, -0.54), xlabel="Tasks", title=title)
    _save(fig, "08_full8_dataset_inventory")


def historical_v05_same_accuracy() -> None:
    source = ROOT / "results/darc_v05_offline_rl_budgetfix_31102026/tables/aggregate_results.csv"
    names = (
        ("DARC v0.5 Myopic i0", "DARC v0.5 · myopic_targets · i0"),
        ("C3 MultiHistory Continuation", "C3 MultiHistory Continuation"),
        ("C3 MultiHistory Myopic", "C3 MultiHistory Myopic"),
    )
    full_budget = {
        row["policy"]: row for row in _read(source) if float(row["budget_fraction"]) == 1.0
    }
    results = [full_budget[policy] for _, policy in names]
    accuracy = {float(row["accuracy_mean"]) for row in results}
    if len(accuracy) != 1:
        raise ValueError("The same-accuracy figure requires equal accuracy for all three policies")
    score = accuracy.pop() * 100
    tokens = [float(row["teacher_tokens_mean"]) / 1000 for row in results]

    fig, ax = plt.subplots(figsize=(9.2, 3.25), layout="constrained")
    fig.suptitle(f"DARC v0.5 matches C3 at {score:.2f}% with fewer Teacher tokens",
                 color=INK, fontsize=15, weight="bold")
    positions = range(len(names))
    bars = ax.barh(positions, tokens, color=[ACCENT, MUTED, MUTED], height=0.44)
    ax.bar_label(bars, labels=[f"{value:.0f}K" for value in tokens], padding=6)
    ax.set_yticks(positions, [label for label, _ in names])
    ax.get_yticklabels()[0].set_color(ACCENT)
    ax.get_yticklabels()[0].set_fontweight("bold")
    _finish_axis(ax)
    ax.set(xlim=(0, 418), ylim=(2.55, -0.62),
           xlabel="Actual Teacher tokens (thousands)",
           title=f"{results[0]['tasks']} validation tasks  •  full budget  •  mean of {results[0]['seeds']} seeds")
    _save(fig, "darc_v05_vs_c3_matched_accuracy",
          output=ROOT / "results/final_report_241026/previews")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presentation", action="store_true", help="Render presentation figures for both reports.")
    args = parser.parse_args()
    _style()
    if args.presentation:
        from plot_qwen38_paper_report_figures import _load_full8

        task_rows, paths = _load_full8()
        learned_full_budget()
        learned_budget_deltas()
        full8_counterfactual_coverage(task_rows, paths)
        full8_inventory(task_rows, paths)
        historical_v05_same_accuracy()
        print(f"Created four 297-task JPEGs in {OUTPUT} and one historical JPEG.")
    else:
        accuracy_full_budget()
        accuracy_token_frontier()
        cost_efficiency()
        intervention_quality()
        print(f"Created four JPEG figures in {OUTPUT}")


if __name__ == "__main__":
    main()
