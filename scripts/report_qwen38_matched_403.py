#!/usr/bin/env python3
"""Join completed Full-Tree OOF decisions to the matched 403-task token ledger."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MATCHED = ROOT / "results/darc_qwen38_direct_solve_503_gpu2"
FULLTREE = ROOT / "results/darc_qwen38_fulltree_403"
BASELINES = ("SSS", "Direct Solve", "VSS", "SVS", "SSV", "VVS", "VSV", "SVV", "VVV")
DARC = "DARC Full-Tree"
CAPPED = "SSV capped"
ORACLE = "Full-8 offline oracle"
TOKEN_FIELDS = (
    "student_input_tokens",
    "student_output_tokens",
    "teacher_input_tokens",
    "teacher_output_tokens",
    "teacher_reasoning_tokens",
    "student_tokens",
    "teacher_tokens",
    "total_tokens",
    "student_calls",
    "teacher_calls",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_comparison():
    fixed = read_csv(MATCHED / "tables/matched_403_full_token_by_task.csv")
    branches = {(row["task_key"], row["method"]): row for row in fixed}
    tasks = {key for key, method in branches if method == "SSS"}
    if (
        len(tasks) != 403
        or len(fixed) != len(tasks) * len(BASELINES)
        or set(branches) != {(key, method) for key in tasks for method in BASELINES}
    ):
        raise ValueError("Expected exactly one fixed token ledger row per method and task")
    cap = sum(int(branches[key, "Direct Solve"]["teacher_tokens"]) for key in tasks)
    integrity = json.loads((FULLTREE / "run_manifest.json").read_text())
    folds = {row["task_key"]: row["fold"] for row in read_csv(FULLTREE / "tables/task_folds.csv")}
    if set(folds) != tasks or integrity["frozen_test_accessed"] or integrity["validation_accessed"]:
        raise ValueError("Full-Tree coverage or split is incompatible with matched replay")
    expected_seeds = {20261031, 20261101, 20261117}
    replay = defaultdict(dict)
    for row in read_csv(FULLTREE / "tables/deterministic_task_results.csv"):
        fraction = float(row["budget_fraction"])
        budget = round(fraction * integrity["reference_budget_per_task"] * len(tasks))
        anchored = row["variant"] == "cp3_anchor"
        if not anchored and (row["policy"] != "Always CP3" or budget != cap):
            continue
        key = row["task_key"]
        if anchored and row["fold"] != folds[key]:
            raise ValueError(f"Invalid held-out fold for {key}")
        ledger = branches[key, row["sequence"]]
        correct = int(row["correct"])
        if correct != int(ledger["passed"] == "True") or any(
            int(row[field]) != int(ledger[field]) for field in ("teacher_tokens", "teacher_calls")
        ):
            raise ValueError(f"Replay and path ledger disagree for {key} / {row['sequence']}")
        group = DARC if anchored else CAPPED, budget, int(row["seed"])
        if key in replay[group]:
            raise ValueError(f"Duplicate replay row for {group} / {key}")
        replay[group][key] = {
            "method": group[0],
            "teacher_budget": budget,
            "seed": group[2],
            "task_key": key,
            "dataset": ledger["dataset"],
            "fold": row["fold"],
            "sequence": row["sequence"],
            "passed": correct,
            **{field: int(ledger[field]) for field in TOKEN_FIELDS},
            "sss_passed": int(ledger["baseline_passed"] == "True"),
            "direct_solve_passed": int(branches[key, "Direct Solve"]["passed"] == "True"),
            **{field: int(row[field]) for field in ("helpful_calls", "harmful_calls", "no_change_calls")},
        }
    operating_points = {(method, budget) for method, budget, _ in replay}
    max_budget = round(integrity["reference_budget_per_task"] * len(tasks))
    if not {(DARC, cap), (DARC, max_budget), (CAPPED, cap)} <= operating_points:
        raise ValueError("Missing prespecified DARC or capped CP3 operating point")
    for method, budget in operating_points:
        if {seed for policy, limit, seed in replay if (policy, limit) == (method, budget)} != expected_seeds:
            raise ValueError(f"Incorrect seeds for {method} at {budget}")
        for seed in expected_seeds:
            rows = replay[method, budget, seed]
            if set(rows) != tasks or sum(r["teacher_tokens"] for r in rows.values()) > budget:
                raise ValueError(f"Invalid replay scope or Teacher budget for {method}, {budget}, {seed}")
    return branches, replay, cap, max_budget


def oracle_comparison(branches, cap):
    """Use the cheapest successful workflow path, falling back to SSS for unsolved tasks."""
    sequences = tuple(method for method in BASELINES if method != "Direct Solve")
    datasets = defaultdict(list)
    per_task = []
    for task_key in sorted(key for key, method in branches if method == "SSS"):
        paths = [branches[task_key, sequence] for sequence in sequences]
        successful = [path for path in paths if path["passed"] == "True"]
        best = (
            min(successful, key=lambda path: (int(path["teacher_tokens"]), path["method"].count("V")))
            if successful
            else paths[0]
        )
        row = {
            **best,
            "sequence": best["method"],
            "method": ORACLE,
            "direct_solve_passed": branches[task_key, "Direct Solve"]["passed"],
        }
        per_task.append(row)
        datasets[row["dataset"]].append(row)
    datasets["combined"] = per_task
    summary = []
    for dataset, rows in datasets.items():
        outcomes = [
            (r["passed"] == "True", r["baseline_passed"] == "True", r["direct_solve_passed"] == "True")
            for r in rows
        ]
        passed = sum(p for p, _, _ in outcomes)
        tokens = {field: sum(int(row[field]) for row in rows) for field in TOKEN_FIELDS}
        summary.append(
            {
                "method": ORACLE,
                "dataset": dataset,
                "tasks": len(rows),
                "passed": passed,
                "accuracy": passed / len(rows),
                "rescued_from_sss": sum(p > s for p, s, _ in outcomes),
                "harmed_from_sss": sum(p < s for p, s, _ in outcomes),
                "wins_vs_direct_solve": sum(p > d for p, _, d in outcomes),
                "losses_vs_direct_solve": sum(p < d for p, _, d in outcomes),
                **tokens,
                "tokens_per_task": tokens["total_tokens"] / len(rows),
                "tokens_per_pass": tokens["total_tokens"] / passed,
                "teacher_budget": cap,
            }
        )
    combined = next(row for row in summary if row["dataset"] == "combined")
    if combined["teacher_tokens"] > cap or combined["harmed_from_sss"]:
        raise ValueError("Full-8 oracle ceiling is infeasible at the matched cap or loses an SSS pass")
    return per_task, summary


def aggregate(replay):
    per_seed = []
    fields = (*TOKEN_FIELDS, "helpful_calls", "harmful_calls", "no_change_calls")
    for (method, budget, seed), rows in sorted(replay.items()):
        datasets = sorted({row["dataset"] for row in rows.values()})
        for dataset in ("combined", *datasets):
            group = [row for row in rows.values() if dataset in ("combined", row["dataset"])]
            passed = sum(row["passed"] for row in group)
            per_seed.append(
                {
                    "method": method,
                    "teacher_budget": budget,
                    "dataset": dataset,
                    "seed": seed,
                    "tasks": len(group),
                    "passed": passed,
                    "accuracy": passed / len(group),
                    "rescued_from_sss": sum(row["passed"] > row["sss_passed"] for row in group),
                    "harmed_from_sss": sum(row["passed"] < row["sss_passed"] for row in group),
                    "wins_vs_direct_solve": sum(row["passed"] > row["direct_solve_passed"] for row in group),
                    "losses_vs_direct_solve": sum(
                        row["passed"] < row["direct_solve_passed"] for row in group
                    ),
                    **{field: sum(row[field] for row in group) for field in fields},
                }
            )
    groups = defaultdict(list)
    for row in per_seed:
        groups[row["method"], row["teacher_budget"], row["dataset"]].append(row)
    averages = []
    for _, group in sorted(groups.items()):
        first = group[0]
        row = {field: first[field] for field in ("method", "teacher_budget", "dataset", "tasks")}
        row.update(
            {
                field: float(np.mean([r[field] for r in group]))
                for field in (
                    "passed",
                    "accuracy",
                    "rescued_from_sss",
                    "harmed_from_sss",
                    "wins_vs_direct_solve",
                    "losses_vs_direct_solve",
                    *fields,
                )
            }
        )
        row["accuracy_seed_sd_pp"] = 100 * float(np.std([r["accuracy"] for r in group], ddof=1))
        row["tokens_per_task"] = row["total_tokens"] / row["tasks"]
        row["tokens_per_pass"] = row["total_tokens"] / row["passed"]
        averages.append(row)
    return per_seed, averages


def paired_accuracy(branches, replay, cap, max_budget):
    tasks = sorted(key for key, method in branches if method == "SSS")
    dataset = np.asarray([branches[key, "SSS"]["dataset"] for key in tasks])
    rng = np.random.default_rng(42)
    strata = [np.flatnonzero(dataset == name) for name in sorted(set(dataset))]
    samples = np.column_stack([rng.choice(rows, (10_000, len(rows)), replace=True) for rows in strata])
    seeds = sorted({seed for _, _, seed in replay})
    rows = []
    for budget in (cap, max_budget):
        policy = np.asarray([[replay[DARC, budget, seed][key]["passed"] for key in tasks] for seed in seeds])
        for baseline in ("Direct Solve", CAPPED if budget == cap else "SSV"):
            if baseline == CAPPED:
                reference = np.asarray(
                    [[replay[CAPPED, cap, seed][key]["passed"] for key in tasks] for seed in seeds]
                )
            else:
                reference = np.asarray([branches[key, baseline]["passed"] == "True" for key in tasks])
            diff = policy - reference
            low, high = np.quantile(diff.mean(axis=0)[samples].mean(axis=1) * 100, [0.025, 0.975])
            rows.append(
                {
                    "method": DARC,
                    "teacher_budget": budget,
                    "baseline": baseline,
                    "gain_pp": 100 * diff.mean(),
                    "ci95_low_pp": low,
                    "ci95_high_pp": high,
                    "mean_task_wins": np.sum(diff > 0, axis=1).mean(),
                    "mean_task_losses": np.sum(diff < 0, axis=1).mean(),
                }
            )
    return rows


def table(rows):
    lines = [
        "| Policy | Correct / 403 | Accuracy | Student tokens | Teacher tokens | "
        "Total tokens | Tokens per correct |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        passed = float(row["passed"])
        count = f"{passed:.0f}" if passed.is_integer() else f"{passed:.2f}"
        costs = " | ".join(
            f"{float(row[field]):,.0f}"
            for field in (
                "student_tokens",
                "teacher_tokens",
                "total_tokens",
                "tokens_per_pass",
            )
        )
        lines.append(f"| {row['method']} | {count} | {100 * float(row['accuracy']):.2f}% | {costs} |")
    return "\n".join(lines)


def plot(rows, cap, max_budget):
    plt.switch_backend("Agg")
    colors = {DARC: "#7a359b", CAPPED: "#ad7716", "Direct Solve": "#127d91", "SSV": "#2365a1"}
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained", sharey=True)
    for ax, metric, label in zip(
        axes, ("teacher_tokens", "total_tokens"), ("Teacher tokens", "Student + Teacher tokens"), strict=True
    ):
        for row in rows:
            method = row["method"]
            budget = row.get("teacher_budget")
            highlighted = method in colors
            if method == DARC and budget not in (cap, max_budget):
                continue
            x = float(row[metric]) / 1e6
            y = float(row["accuracy"]) * 100
            ax.scatter(
                x,
                y,
                color=colors.get(method, "#8496a8"),
                s=85 if highlighted else 30,
                marker="D" if method == DARC else "o",
                zorder=3 if highlighted else 2,
            )
            if highlighted or method in ("SSS", "VVV", "VSV", "SVV"):
                point = method if method != DARC else ("DARC · matched" if budget == cap else "DARC · full")
                dx, dy = {
                    "SSV": (7, 10),
                    "DARC · matched": (9, -15),
                    "DARC · full": (7, -10),
                    CAPPED: (-7, 12),
                    "Direct Solve": (8, 10) if metric == "total_tokens" else (-8, 10),
                    "VSV": (5, 8),
                    "SVV": (-7, -11),
                    "VVV": (-8, 10),
                }.get(point, (6, 5))
                ax.annotate(
                    point,
                    (x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="right" if dx < 0 else "left",
                    va="center",
                    fontsize=8,
                    color=colors.get(method, "#435263"),
                )
        ax.set(xlabel=f"{label} (millions)", ylim=(36, 67))
        ax.margins(x=0.10)
        ax.grid(color="#dde4eb", linewidth=0.65, zorder=0)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Final accuracy (%)")
    figure.suptitle(
        "DARC vs. direct solving and fixed verification on 403 tasks", fontsize=13, weight="semibold"
    )
    figure.savefig(MATCHED / "report/matched_403_accuracy_total_tokens.pdf")
    figure.savefig(
        MATCHED / "report/matched_403_accuracy_total_tokens.jpg", dpi=135, pil_kwargs={"quality": 85}
    )
    plt.close(figure)


def update_reports(base, averages, pairs, cap, max_budget):
    combined = [row for row in base if row["dataset"] == "combined"]
    cap_labels = {cap: "matched cap", round(max_budget / 2): "50% cap", max_budget: "full cap"}
    selected = [
        row for row in averages if row["dataset"] == "combined" and row["teacher_budget"] in cap_labels
    ]
    labels = [
        dict(
            row,
            method=(
                f"{DARC} ({cap_labels[row['teacher_budget']]})"
                if row["method"] == DARC
                else "SSV (matched cap)"
            ),
        )
        for row in selected
    ]
    report = MATCHED / "report/qwen38_matched_403_token_accounting.md"
    original = report.read_text(encoding="utf-8").split("\n## DARC Full-Tree OOF\n", 1)[0]
    intro, sections = original.split("\n## Accounting protocol\n", 1)
    intro = intro.split("\n| Policy |", 1)[0].replace(
        "and fixed verification", "vs. fixed verification and DARC"
    )
    contrasts = "\n".join(
        f"| {row['teacher_budget']:,} | {row['baseline']} | {row['gain_pp']:+.2f} pp | "
        f"[{row['ci95_low_pp']:+.2f}, {row['ci95_high_pp']:+.2f}] pp |"
        for row in pairs
    )
    darc_matched = next(row for row in selected if row["method"] == DARC and row["teacher_budget"] == cap)
    darc_full = next(row for row in selected if row["method"] == DARC and row["teacher_budget"] == max_budget)
    direct = next(row for row in combined if row["method"] == "Direct Solve")
    ssv = next(row for row in combined if row["method"] == "SSV")
    matched_delta = 100 * (darc_matched["accuracy"] - float(direct["accuracy"]))
    full_delta = 100 * (darc_full["accuracy"] - float(ssv["accuracy"]))
    matched_total_delta = 100 * (darc_matched["total_tokens"] / float(direct["total_tokens"]) - 1)
    full_total_delta = 100 * (darc_full["total_tokens"] / float(ssv["total_tokens"]) - 1)
    cp3_matched = next(row for row in pairs if row["baseline"] == CAPPED)
    oracle = next(row for row in combined if row["method"] == ORACLE)
    report.write_text(
        intro.rstrip()
        + "\n\n"
        + table([row for row in combined if row["method"] != ORACLE] + labels + [oracle])
        + "\n\n## Accounting protocol\n"
        + sections.rstrip()
        + "\n\n## DARC Full-Tree OOF\n\n"
        "The predefined CP3-anchored controller was fitted with five task-level folds and three seeds. "
        "Each task used a model that excluded that task. The encoder was frozen and the budget scale for "
        "each model was fitted inside its training fold. DARC and capped SSV use identical "
        f"task orders and a 30,000-token per-call admission reserve. The matched global cap is {cap:,} "
        "Teacher tokens, equal to aggregate Direct Solve usage. "
        f"The full cap is {max_budget:,} Teacher tokens. "
        "The cap measures admissible spend. Table costs show realized spend. DARC and capped SSV rows are "
        "three-seed means. Combined tokens exclude the frozen encoder and the controller overhead.\n\n"
        "| DARC cap | Reference | Accuracy difference | Paired task bootstrap 95% CI |\n"
        "|---:|---|---:|---:|\n" + contrasts + "\n\n"
        f"DARC at the matched cap differs from Direct Solve by {matched_delta:+.2f} pp and "
        f"{matched_total_delta:+.1f}% in combined tokens. At the full cap, DARC differs from unrestricted "
        f"SSV by {full_delta:+.2f} pp and {full_total_delta:+.1f}% in combined tokens.\n\n"
        "Bootstrap resamples tasks within benchmark after averaging paired decisions across seeds. "
        "Intervals describe the recorded replays conditional on their fitted models and budget ledgers. "
        "This is internal OOF on the 403-task cohort.\n\n"
        "## Full-8 offline oracle\n\n"
        f"The observed ceiling is {oracle['passed']}/403 ({oracle['accuracy']:.2%}). "
        "The oracle uses benchmark outcomes to select a correct cached branch with the lowest Teacher cost "
        "for each task, breaking ties by the number of Verify calls. It uses SSS on unsolved tasks. "
        f"The selected branches use {oracle['teacher_tokens']:,} Teacher tokens, "
        f"within the {cap:,} matched cap. "
        "The ceiling covers the eight workflow branches. Direct Solve is evaluated separately. "
        "This is an offline diagnostic reference.\n\n"
        "![DARC and baseline accuracy against actual Teacher and combined tokens]"
        "(matched_403_accuracy_total_tokens.jpg)\n",
        encoding="utf-8",
    )
    main = ROOT / "src/final_report_221126.md"
    content = main.read_text(encoding="utf-8").split("\n## 3. Direct Solve và DARC trên 403 task\n", 1)[0]
    content = content.replace(
        "**Phạm vi:** 297 Qwen3.8 Full-8 training tasks và paper-adapted verification baselines.",
        "**Phạm vi:** Benchmark 297 task và so sánh mở rộng DARC với Direct Solve trên 403 task.",
        1,
    )
    partial = [row for row in combined if row["method"] in ("SSS", "Direct Solve", "SSV", "SVV", "VVV")]
    relative = "../results/darc_qwen38_direct_solve_503_gpu2/report/"
    main.write_text(
        content.rstrip() + "\n\n## 3. Direct Solve và DARC trên 403 task\n\n"
        "Cohort mở rộng gồm 75 HumanEval, 72 LiveCodeBench và 256 BigCodeBench. "
        "DARC dùng 5-fold OOF theo task với CP3 anchor, báo cáo trung bình 3 seed. "
        f"DARC và SSV ở mốc matched cap dùng cùng trần {cap:,} Teacher tokens, bằng "
        "lượng Teacher thực dùng của Direct Solve. Các cột token ghi mức thực dùng và "
        "đã tính reasoning trong Teacher output. Total cộng thêm Student trên đường đi đã chọn.\n\n"
        + table(partial + labels + [oracle])
        + "\n\n"
        f"Ở matched cap, chênh lệch của DARC so với Direct Solve là {matched_delta:+.2f} điểm phần trăm "
        f"và {matched_total_delta:+.1f}% tổng tokens. Ở full cap, chênh lệch của DARC so với SSV là "
        f"{full_delta:+.2f} điểm phần trăm và {full_total_delta:+.1f}% tổng tokens.\n\n"
        f"Ở cùng trần với SSV, DARC chênh {cp3_matched['gain_pp']:+.2f} điểm phần trăm "
        f"(CI 95% [{cp3_matched['ci95_low_pp']:+.2f}, {cp3_matched['ci95_high_pp']:+.2f}]). "
        "Đánh giá dùng OOF nội bộ trên 403 task. Tổng tokens chưa gồm chi phí encoder/controller.\n\n"
        f"**Full-8 Oracle** giải được **{oracle['passed']}/403 task ({oracle['accuracy']:.2%})** bằng cách "
        "dùng kết quả benchmark để chọn nhánh đúng rẻ nhất theo Teacher tokens. "
        f"Trong đó {oracle['rescued_from_sss']} task được cứu so với SSS. "
        "Oracle là cận trên quan sát được của tám nhánh workflow. Direct Solve được đánh giá riêng.\n\n"
        "![So sánh accuracy và chi phí token trên 403 task]"
        f"({relative}matched_403_accuracy_total_tokens.jpg)\n\n"
        f"[Bảng đầy đủ và khoảng tin cậy paired]({relative}qwen38_matched_403_token_accounting.md)\n",
        encoding="utf-8",
    )


def main():
    branches, replay, cap, max_budget = load_comparison()
    per_seed, averages = aggregate(replay)
    pairs = paired_accuracy(branches, replay, cap, max_budget)
    tables = MATCHED / "tables"
    summary_path = tables / "matched_403_full_token_summary.csv"
    base = [row for row in read_csv(summary_path) if row["method"] in BASELINES]
    if Counter(row["method"] for row in base) != Counter({method: 4 for method in BASELINES}):
        raise ValueError("The fixed baseline summary is incomplete")
    oracle_tasks, oracle_summary = oracle_comparison(branches, cap)
    rows = [row for row in averages if row["teacher_budget"] in (cap, round(max_budget / 2), max_budget)]
    merged = [dict(row, method=f"{row['method']} ({row['teacher_budget']:,} cap)") for row in rows]
    fields = list(dict.fromkeys((*base[0], "teacher_budget", "accuracy_seed_sd_pp")))
    comparison = [{field: row.get(field, "") for field in fields} for row in merged + oracle_summary]
    write_csv(summary_path, base + comparison, fields)
    write_csv(tables / "matched_403_oracle_by_task.csv", oracle_tasks)
    write_csv(tables / "matched_403_darc_summary.csv", averages)
    write_csv(tables / "matched_403_darc_per_seed.csv", per_seed)
    write_csv(
        tables / "matched_403_darc_by_task.csv", [row for group in replay.values() for row in group.values()]
    )
    write_csv(tables / "matched_403_darc_paired_accuracy.csv", pairs)
    plot([row for row in base + averages if row["dataset"] == "combined"], cap, max_budget)
    update_reports(base + oracle_summary, averages, pairs, cap, max_budget)


if __name__ == "__main__":
    main()
