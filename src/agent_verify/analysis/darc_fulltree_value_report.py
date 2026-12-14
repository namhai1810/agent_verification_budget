"""Matched OOF comparisons and descriptive, task-clustered intervals."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from agent_verify.analysis.darc_fulltree_experiment import _write_csv
from agent_verify.analysis.darc_fulltree_value import (
    DIRECT,
    POLICY_BASELINES,
    TEACHER_ORACLE,
    TOTAL_ORACLE,
    VARIANTS,
)

ORACLES = {TEACHER_ORACLE, TOTAL_ORACLE}


def _interval(values: np.ndarray, draws: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float]:
    bootstrap = sum(np.einsum("bi,i->b", counts, values[index]) for index, counts in draws) / len(values)
    return tuple(float(value) for value in np.quantile(bootstrap, [0.025, 0.975]))


def _curves(output: Path, summary: list[dict[str, Any]]) -> None:
    styles = {
        "Qwen3 CP3 Anchor": ("#8075ac", "o"),
        "Qwen3 No Anchor": ("#9c6790", "s"),
        VARIANTS["selective_cp3"]: ("#008e82", "^"),
        VARIANTS["fulltree_value"]: ("#135bc0", "D"),
        VARIANTS["fulltree_value_no_attention"]: ("#49a0cf", "v"),
        "Fixed CP3": ("#4b596c", "P"),
        DIRECT: ("#bd6521", "X"),
        TEACHER_ORACLE: ("#2b3038", "*"),
        TOTAL_ORACLE: ("#2b3038", "*"),
    }
    (output / "figures").mkdir(parents=True, exist_ok=True)
    for basis, metric in (("teacher", "teacher_tokens"), ("total", "total_tokens")):
        figure, axis = plt.subplots(figsize=(9, 5.2))
        for policy, (color, marker) in styles.items():
            curve = sorted(
                (
                    row
                    for row in summary
                    if row["policy"] == policy
                    and (
                        row["budget_basis"] == basis
                        if policy in ORACLES
                        else row["budget_basis"] == "teacher"
                    )
                ),
                key=lambda row: row["budget_tokens"],
            )
            if policy == DIRECT:
                curve = curve[:1]
            if curve:
                axis.plot(
                    [row[metric] / 1e6 for row in curve],
                    [row["accuracy_pct"] for row in curve],
                    label=policy,
                    color=color,
                    marker=marker,
                    linewidth=1.4,
                    markersize=6,
                    linestyle="--" if policy in ORACLES else "-",
                    zorder=4 if policy == DIRECT else 3,
                )
        axis.axvline(1.917049, color="#bd6521", alpha=0.4, linestyle=":", linewidth=1)
        axis.set(
            xlabel=f"Actual {'Teacher' if basis == 'teacher' else 'Student + Teacher'} tokens (millions)",
            ylabel="Final accuracy (%)",
            title="Matched out-of-fold comparison · 500 tasks",
        )
        axis.grid(alpha=0.22)
        axis.legend(ncol=2, fontsize=8, frameon=False)
        figure.tight_layout()
        for extension in ("png", "pdf"):
            figure.savefig(output / "figures" / f"accuracy_{basis}_tokens.{extension}", dpi=220)
        plt.close(figure)


def write_comparison(
    *,
    output: Path,
    rows: list[dict[str, Any]],
    keys: tuple[str, ...],
    datasets: tuple[str, ...],
    seeds: tuple[int, ...],
    budgets: dict[float, int],
    oracle_feasibility: list[dict[str, str]],
    repetitions: int,
) -> Path:
    support = {(seed, key) for seed in seeds for key in keys}
    groups = defaultdict(dict)
    for row in rows:
        fraction = float(row["budget_fraction"])
        key = int(row["seed"]), row["task_key"]
        group = groups[row["budget_basis"], fraction, row["policy"]]
        if key in group or int(row["budget_tokens"]) != budgets[fraction]:
            raise ValueError("Duplicate decision row or mismatched budget")
        group[key] = row
    expected = set(VARIANTS.values()) | set(POLICY_BASELINES.values()) | {DIRECT}
    required = {("teacher", fraction, label) for fraction in budgets for label in expected}
    required.update(
        (row["budget_basis"], float(row["budget_fraction"]), row["policy"])
        for row in oracle_feasibility
        if row["feasible"] == "True"
    )
    if set(groups) != required:
        raise ValueError(f"Missing or unexpected policy/budget rows: {set(groups) ^ required}")

    rng = np.random.default_rng(seeds[0])
    draws = []
    dataset_names = np.asarray(datasets)
    for dataset in sorted(set(datasets)):
        index = np.flatnonzero(dataset_names == dataset)
        size = len(index)
        counts = rng.multinomial(size, np.full(size, 1 / size), size=repetitions)
        draws.append((index, counts))

    summary, seed_rows, trajectory_rows, pairs = [], [], [], []
    per_task_accuracy = {}
    max_spend = {}
    total_spend = {}
    for (basis, fraction, policy), group in sorted(groups.items()):
        if group.keys() != support:
            raise ValueError(f"Incomplete seed/task support: {policy}, {basis}, {fraction}")
        aligned = [[group[seed, key] for key in keys] for seed in seeds]
        accuracy = np.asarray([[int(row["correct"]) for row in block] for block in aligned]) * 100.0
        means = accuracy.mean(axis=1)
        per_task = accuracy.mean(axis=0)
        identity = (basis, fraction, policy)
        per_task_accuracy[identity] = per_task
        low, high = _interval(per_task, draws)
        cap = budgets[fraction]
        base = {"policy": policy, "budget_basis": basis, "budget_fraction": fraction, "budget_tokens": cap}
        metrics = ("teacher_tokens", "student_tokens", "total_tokens", "teacher_calls")
        workflow_metrics = (
            "cp1_calls",
            "cp2_calls",
            "cp3_calls",
            "helpful_calls",
            "harmful_calls",
            "no_change_calls",
        )
        per_seed = {
            name: np.asarray([sum(int(row[name]) for row in block) for block in aligned])
            for name in (metrics if policy == DIRECT else (*metrics, *workflow_metrics))
        }
        column = "teacher_tokens" if basis == "teacher" else "total_tokens"
        max_spend[identity] = int(per_seed[column].max())
        total_spend[identity] = int(per_seed["total_tokens"].max())
        budget_feasible = max_spend[identity] <= cap
        if policy != DIRECT and not budget_feasible:
            raise AssertionError(f"Budget violation: {identity}")
        by_seed_distribution: dict[str, int] = defaultdict(int)
        for i, seed in enumerate(seeds):
            values = {name: int(values[i]) for name, values in per_seed.items()}
            seed_rows.append({**base, "seed": seed, "accuracy_pct": means[i], **values})
            for row in aligned[i]:
                by_seed_distribution[str(row["sequence"])] += 1
        for sequence, count in sorted(by_seed_distribution.items()):
            trajectory_rows.append(
                {
                    **base,
                    "sequence": sequence,
                    "task_seed_count": count,
                    "share_pct": 100.0 * count / len(support),
                }
            )
        averaged = {name: float(values.mean()) for name, values in per_seed.items()}
        calls = averaged["teacher_calls"]
        rates = {}
        if policy != DIRECT:
            rates.update(
                {f"cp{cp}_task_rate_pct": 100 * averaged[f"cp{cp}_calls"] / len(keys) for cp in (1, 2, 3)}
            )
            rates.update(
                {
                    f"{name}_rate_pct": 100 * averaged[f"{name}_calls"] / calls if calls else None
                    for name in ("helpful", "harmful", "no_change")
                }
            )
        summary.append(
            {
                **base,
                "accuracy_pct": float(per_task.mean()),
                "accuracy_ci95_low_pct": low,
                "accuracy_ci95_high_pct": high,
                "correct_tasks_mean": float(per_task.mean()) * len(keys) / 100,
                "accuracy_seed_sd_pp": float(means.std(ddof=1)),
                "accuracy_seed_min_pct": float(means.min()),
                "accuracy_seed_max_pct": float(means.max()),
                "budget_feasible_all_seeds": budget_feasible,
                "teacher_tokens_seed_sd": float(per_seed["teacher_tokens"].std(ddof=1)),
                "total_tokens_seed_sd": float(per_seed["total_tokens"].std(ddof=1)),
                **averaged,
                **rates,
            }
        )

    for fraction, cap in budgets.items():
        for basis in ("teacher", "total"):
            if basis == "teacher":
                eligible = {
                    identity[2]: identity
                    for identity in groups
                    if identity[:2] == (basis, fraction) and max_spend[identity] <= cap
                }
            else:
                eligible = {
                    identity[2]: identity
                    for identity in groups
                    if identity[:2] == ("teacher", fraction)
                    and identity[2] != TEACHER_ORACLE
                    and total_spend[identity] <= cap
                }
                identity = (basis, fraction, TOTAL_ORACLE)
                if identity in groups:
                    eligible[TOTAL_ORACLE] = identity
            for first, second in combinations(sorted(eligible), 2):
                a = per_task_accuracy[eligible[first]]
                b = per_task_accuracy[eligible[second]]
                low, high = _interval(a - b, draws)
                pairs.append(
                    {
                        "budget_basis": basis,
                        "budget_fraction": fraction,
                        "budget_tokens": cap,
                        "policy_a": first,
                        "policy_b": second,
                        "accuracy_gain_pp": float((a - b).mean()),
                        "ci95_low_pp": low,
                        "ci95_high_pp": high,
                    }
                )

    operating_points = [
        row for row in summary if row["policy"] not in ORACLES and row["budget_basis"] == "teacher"
    ]
    for row in operating_points:
        for metric in ("teacher_tokens", "total_tokens"):
            row[f"pareto_{metric}"] = not any(
                other[metric] <= row[metric]
                and other["accuracy_pct"] >= row["accuracy_pct"]
                and (other[metric] < row[metric] or other["accuracy_pct"] > row["accuracy_pct"])
                for other in operating_points
            )
    for filename, records in (
        ("task_results", rows),
        ("accuracy_cost", summary),
        ("seed_metrics", seed_rows),
        ("trajectory_distribution", trajectory_rows),
        ("paired_intervals", pairs),
        ("oracle_feasibility", oracle_feasibility),
    ):
        _write_csv(output / "tables" / f"{filename}.csv", records)
    _curves(output, summary)

    lines = [
        "# DARC Full-Tree Value Learning · matched 500-task comparison",
        "",
        "Deterministic out-of-fold replay keeps the original task-disjoint folds, seeds, task order, "
        "and token caps. The schedule and cost weight are fixed before replay. The seven decision "
        "states use frozen Qwen3 embeddings and fold-local metadata scaling. Selective CP3 fits and "
        "evaluates only the `SS` state. The no-attention ablation retains the downstream inputs "
        "and replaces attention with masked mean pooling.",
        "",
        "## Accuracy and token costs by budget",
        "",
        "| Cap (tokens) | Policy | Accuracy (95% CI) | Teacher | Student + Teacher | Seed SD (pp) | "
        "CP1/2/3 (% tasks) | Helpful/Harmful (% calls) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(summary, key=lambda item: (item["budget_tokens"], -item["accuracy_pct"])):
        if row["policy"] == DIRECT and not row["budget_feasible_all_seeds"]:
            continue
        cp = (
            "/".join(f"{row[f'cp{i}_task_rate_pct']:.1f}" for i in (1, 2, 3))
            if row["policy"] != DIRECT
            else "—"
        )
        helpful = row.get("helpful_rate_pct")
        calls = f"{helpful:.1f}/{row['harmful_rate_pct']:.1f}" if helpful is not None else "—"
        lines.append(
            f"| {row['budget_tokens']:,} | {row['policy']} | {row['accuracy_pct']:.2f}% "
            f"[{row['accuracy_ci95_low_pct']:.2f}, {row['accuracy_ci95_high_pct']:.2f}] | "
            f"{row['teacher_tokens']:,.0f} | {row['total_tokens']:,.0f} | "
            f"{row['accuracy_seed_sd_pp']:.2f} | {cp} | {calls} |"
        )
    lines += [
        "",
        "![Accuracy versus Teacher tokens](../figures/accuracy_teacher_tokens.png)",
        "",
        "![Accuracy versus total tokens](../figures/accuracy_total_tokens.png)",
        "",
        "## Budget and oracle interpretation",
        "",
        "- Action values use hindsight-optimal continuation under a per-task allowance. These targets can "
        "be optimistic given only the current state at inference. They rely on the eight cached branches "
        "and do not estimate sampling variance or the global opportunity cost of spending now.",
        "- Value policies allocate a per-task allowance from the global balance divided by unfinished "
        "tasks, capped by the fold-local VVV mean. Targets and value replay both debit completed Verify "
        "calls from this allowance. The historical Qwen3 policies refresh the global share each checkpoint. "
        "A value misprediction can exceed the shadow allowance. The strict Teacher ledger uses the same "
        "hard reserve as the historical replay and debits recorded cost after selection.",
        "- Deployable policies and Fixed CP3 replay under the original Teacher caps. The total-cost plot "
        "shows these runs on the Student + Teacher cost axis. The total-budget oracle applies the same "
        "numerical caps to total tokens. An infeasible cap cannot fund even the cheapest complete workflow "
        "for every task. Direct Solve is a single fixed-cost reference.",
        "- The offline oracle sees all terminal outcomes. The cheapest path per task starts the allocation. "
        "Each cheapest successful upgrade adds one correct task. The oracle has no online reserve "
        "or ordering.",
        "- Paired 95% intervals bootstrap aligned tasks within each benchmark after averaging seed outcomes. "
        "They describe the completed replays with their realized allocations. Direct Solve and oracle "
        "decisions are reused across seeds. Helpful/Harmful flips each chosen Verify to Skip "
        "while preserving the other actions of the trajectory.",
        "",
        "## Tables and confidence intervals",
        "",
        "Paired accuracy differences at the Direct Solve reference cap and at full Teacher budget.",
        "",
        "| Teacher cap | Policy | Reference | Gain (pp) | Paired 95% CI (pp) |",
        "|---:|---|---|---:|---:|",
    ]
    value_labels = set(VARIANTS.values())
    comparisons = {"Fixed CP3", "Qwen3 CP3 Anchor"}
    for pair in pairs:
        a, b = pair["policy_a"], pair["policy_b"]
        if pair["budget_basis"] != "teacher" or pair["budget_tokens"] not in {
            1_917_049,
            max(budgets.values()),
        }:
            continue
        if a in value_labels and b in comparisons:
            policy, reference, sign = a, b, 1
        elif b in value_labels and a in comparisons:
            policy, reference, sign = b, a, -1
        else:
            continue
        low, high = sorted([sign * pair["ci95_low_pp"], sign * pair["ci95_high_pp"]])
        lines.append(
            f"| {pair['budget_tokens']:,} | {policy} | {reference} | "
            f"{sign * pair['accuracy_gain_pp']:+.2f} | [{low:+.2f}, {high:+.2f}] |"
        )
    lines += [
        "",
        "- [Accuracy and cost summary](../tables/accuracy_cost.csv)",
        "- [Paired 95% confidence intervals](../tables/paired_intervals.csv)",
        "- [Seed stability](../tables/seed_metrics.csv)",
        "- [Checkpoint trajectory distributions](../tables/trajectory_distribution.csv)",
        "- [Offline oracle feasibility](../tables/oracle_feasibility.csv)",
        "- [Task-level outcomes and cost ledger](../tables/task_results.csv)",
        "",
    ]
    path = output / "report" / "comparison.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
