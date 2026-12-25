"""Matched accuracy/cost comparison for sampled and exact Full-Tree policies."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from agent_verify.analysis.darc_fulltree_experiment import _write_csv
from agent_verify.analysis.darc_fulltree_value_report import _interval

ALGORITHMS = ("ppo", "grpo", "a2c")
PROFILES = ("cp3_anchor", "no_anchor")
STYLES = {
    "ppo": ("#2364ad", "o"),
    "grpo": ("#008878", "s"),
    "a2c": ("#a64d78", "^"),
    "exact": ("#3d4655", "P"),
    "fixed": ("#8493a1", "v"),
    "direct": ("#b85e1b", "D"),
}


def write_rl_report(
    output: Path,
    rows: list[dict[str, Any]],
    *,
    keys: tuple[str, ...],
    datasets: tuple[str, ...],
    seeds: list[int],
    fractions: list[float],
    budgets: dict[float, int],
    repetitions: int,
) -> Path:
    groups = defaultdict(dict)
    for row in rows:
        block = (row["encoder"], row["algorithm"], row["variant"], float(row["budget_fraction"]))
        key = int(row["seed"]), row["task_key"]
        if key in groups[block]:
            raise ValueError(f"Duplicate task and seed in {block}: {key}")
        groups[block][key] = row
    support = {(seed, key) for seed in seeds for key in keys}
    expected = {
        (enc, algo, profile, f)
        for enc in ("qwen3", "unixcoder")
        for algo in (*ALGORITHMS, "exact")
        for profile in PROFILES
        for f in fractions
    }
    expected.update(("—", algo, "—", f) for algo in ("fixed", "direct") for f in fractions)
    if set(groups) != expected or any(block.keys() != support for block in groups.values()):
        raise ValueError("Incomplete policy/seed/task/budget support in the comparison")

    rng = np.random.default_rng(seeds[0])
    draws = []
    for dataset in sorted(set(datasets)):
        indices = np.flatnonzero(np.asarray(datasets) == dataset)
        n = len(indices)
        draws.append((indices, rng.multinomial(n, np.full(n, 1.0 / n), size=repetitions)))
    summary, seed_rows, effects = [], [], []
    per_task = {}
    fields = ("teacher_tokens", "student_tokens", "total_tokens")
    for block, by_key in sorted(groups.items()):
        encoder, algo, variant, fraction = block
        base = {
            "encoder": encoder,
            "algorithm": algo,
            "variant": variant,
            "budget_fraction": fraction,
            "budget_tokens": budgets[fraction],
        }
        aligned = [[by_key[seed, key] for key in keys] for seed in seeds]
        correctness = np.asarray([[int(row["correct"]) for row in batch] for batch in aligned]) * 100.0
        per_seed_accuracy = correctness.mean(axis=1)
        per_task[block] = correctness.mean(axis=0)
        low, high = _interval(per_task[block], draws)
        per_seed_cost = {
            field: [sum(int(row[field]) for row in batch) for batch in aligned] for field in fields
        }
        eligible = max(per_seed_cost["teacher_tokens"]) <= budgets[fraction]
        if algo != "direct" and not eligible:
            raise AssertionError(f"Replay exceeds the shared Teacher-token cap: {block}")
        counts = {}
        for field in (
            "cp1_calls",
            "cp2_calls",
            "cp3_calls",
            "helpful_calls",
            "harmful_calls",
            "no_change_calls",
        ):
            if algo != "direct":
                counts[field] = np.mean([sum(int(row[field]) for row in batch) for batch in aligned])
        for i, seed in enumerate(seeds):
            seed_rows.append(
                {
                    **base,
                    "seed": seed,
                    "accuracy_pct": per_seed_accuracy[i],
                    **{name: values[i] for name, values in per_seed_cost.items()},
                }
            )
        summary.append(
            {
                **base,
                "accuracy_pct": float(per_task[block].mean()),
                "accuracy_ci95_low_pct": low,
                "accuracy_ci95_high_pct": high,
                "seed_sd_pp": float(per_seed_accuracy.std(ddof=1)),
                "fits_teacher_cap": eligible,
                **{name: np.mean(v) for name, v in per_seed_cost.items()},
                **counts,
            }
        )
    for row in summary:
        enc, algo, profile, fraction = (
            row[k] for k in ("encoder", "algorithm", "variant", "budget_fraction")
        )
        if algo not in ALGORITHMS:
            continue
        actual = per_task[enc, algo, profile, fraction]
        for label, baseline in [
            ("Matching exact objective", (enc, "exact", profile, fraction)),
            ("Fixed CP3", ("—", "fixed", "—", fraction)),
        ]:
            difference = actual - per_task[baseline]
            low, high = _interval(difference, draws)
            effects.append(
                {
                    "encoder": enc,
                    "algorithm": algo,
                    "variant": profile,
                    "budget_fraction": fraction,
                    "reference": label,
                    "gain_pp": float(difference.mean()),
                    "ci95_low_pp": low,
                    "ci95_high_pp": high,
                }
            )
    for stem, records in (
        ("accuracy_cost", summary),
        ("seed_metrics", seed_rows),
        ("paired_accuracy", effects),
    ):
        _write_csv(output / "tables" / f"{stem}.csv", records)
    _plot(output, summary)

    lines = [
        "# PPO, GRPO, and A2C on DARC Full-Tree 500",
        "",
        "Three algorithms × two frozen encoders × anchor on/off. Each new configuration fits three seeds "
        "and five task-disjoint folds. The original exact-objective policy is matched by encoder and anchor. "
        "PPO and GRPO reuse sampled rollouts for four updates. A2C uses one synchronous update. GRPO samples "
        "eight paths per task and budget and uses group-relative rewards. Training compute differs by "
        "method.",
        "",
        "## Full Teacher cap",
        "",
        "| Encoder | Policy | Anchor | Accuracy (95% CI) | Teacher tokens | Total tokens | Seed SD (pp) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in sorted((r for r in summary if r["budget_fraction"] == 1.0), key=lambda r: -r["accuracy_pct"]):
        lines.append(
            f"| {row['encoder']} | {row['algorithm'].upper()} | {row['variant']} | "
            f"{row['accuracy_pct']:.2f}% [{row['accuracy_ci95_low_pct']:.2f}, "
            f"{row['accuracy_ci95_high_pct']:.2f}] | {row['teacher_tokens']:,.0f} | "
            f"{row['total_tokens']:,.0f} | {row['seed_sd_pp']:.2f} |"
        )
    lines += [
        "",
        "![Accuracy and Teacher tokens](../figures/accuracy_teacher_tokens.jpg)",
        "",
        "![Accuracy and total tokens](../figures/accuracy_total_tokens.jpg)",
        "",
        "Accuracy intervals resample paired task IDs within each benchmark with seeds averaged per task. "
        "Replay uses the same reserve and actual Teacher-token cap for every policy. The total-token plot "
        "adds Student usage after replay. Direct Solve is shown at its actual cost and repeated in the CSVs "
        "as a reference across caps. Check `fits_teacher_cap` for eligibility. Training only samples "
        "pre-recorded Full-8 task environments. No live model is queried. Controller compute is separate "
        "from Student and Teacher token counts.",
        "",
        "- [Accuracy, token use, checkpoint counts and effects by budget](../tables/accuracy_cost.csv)",
        "- [Seed-level metrics](../tables/seed_metrics.csv)",
        "- [Paired differences versus exact optimization and Fixed CP3](../tables/paired_accuracy.csv)",
        "",
    ]
    path = output / "report/comparison.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _plot(output: Path, summary: list[dict[str, Any]]) -> None:
    target = output / "figures"
    target.mkdir(parents=True, exist_ok=True)
    for metric, title in (("teacher_tokens", "Teacher"), ("total_tokens", "Student + Teacher")):
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), sharex=True, sharey=True)
        fig.subplots_adjust(top=0.89, bottom=0.15, wspace=0.14, hspace=0.28)
        fig.suptitle(f"Full-Tree policy comparison · Accuracy vs {title} tokens", weight="bold")
        for ax, (enc, profile) in zip(
            axes.flat, [(e, p) for e in ("qwen3", "unixcoder") for p in PROFILES], strict=True
        ):
            for algo, (color, marker) in STYLES.items():
                curve = [
                    r
                    for r in summary
                    if r["algorithm"] == algo
                    and ((r["encoder"], r["variant"]) == (enc, profile) or algo in ("fixed", "direct"))
                ]
                points = sorted(curve, key=lambda r: r["budget_fraction"])
                if algo == "direct":
                    points = points[-1:]
                label = {"fixed": "Fixed CP3", "exact": "Exact Full-Tree", "direct": "Direct Solve"}.get(
                    algo, algo.upper()
                )
                ax.plot(
                    [r[metric] / 1e6 for r in points],
                    [r["accuracy_pct"] for r in points],
                    label=label,
                    color=color,
                    marker=marker,
                    markersize=4,
                    linewidth=1.5,
                    linestyle="--" if algo in ("exact", "fixed") else "-",
                )
            ax.set_title(f"{enc} · {profile.replace('_', ' ')}", weight="bold")
            ax.grid(alpha=0.23)
            ax.spines[["top", "right"]].set_visible(False)
        fig.supxlabel("Actual tokens (millions)", y=0.085)
        fig.supylabel("Final accuracy (%)", x=0.035)
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False)
        for extension in ("jpg", "pdf"):
            fig.savefig(target / f"accuracy_{metric}.{extension}", dpi=150)
        plt.close(fig)
