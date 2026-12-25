#!/usr/bin/env python3
"""Build offline tables and paper figures for the 500-task Qwen3.8 comparison."""

import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Patch
from report_qwen38_matched_403 import read_csv, write_csv

from agent_verify.analysis.darc_v052_synergy_audit import load_expanded_train_groups

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DIRECT_RUN = RESULTS / "darc_qwen38_direct_solve_503_gpu2"
OUTPUT = RESULTS / "darc_qwen38_matched_500"
FIGURES = OUTPUT / "figures"
TABLES = OUTPUT / "tables"
SEQUENCES = ("SSS", "VSS", "SVS", "SSV", "VVS", "VSV", "SVV", "VVV")
METHODS = ("SSS", "Direct Solve", *SEQUENCES[1:], "Oracle")
COLORS = {"Direct Solve": "#047868", "SSV": "#2851A3", "Oracle": "#995811"}
BASE = "#526479"
INK = "#19283B"


def load_trees():
    config = yaml.safe_load((ROOT / "configs/darc_qwen38_direct_solve_503_gpu2.yaml").read_text())
    data = config["data"]
    runs = [ROOT / value for value in data["completed_run_dirs"]]
    runs.append(RESULTS / "darc_qwen38_full121_gpu0")
    direct = {row["task_key"]: row for row in read_csv(DIRECT_RUN / "tables/task_results.csv")}
    source = {}
    for run in runs:
        for path in sorted((run / "task_checkpoints").glob("*.json")):
            tree = json.loads(path.read_text())
            if tree["status"] != "completed":
                continue
            key = tree["task_key"]
            if key in source or set(tree["trajectories"]) != set(SEQUENCES):
                raise ValueError(f"Duplicate or incomplete Full-8 tree for {key}")
            source[key] = path
    keys = sorted(direct.keys() & source.keys())
    if (len(direct), len(source), len(keys)) != (503, 520, 500):
        raise ValueError("Expected 503 Direct Solve records, 520 Full-8 trees and exactly 500 common tasks")
    old, extension = load_expanded_train_groups(
        ROOT / data["frozen_root"],
        RESULTS / "cbv_train_l2_extension_12112026",
        RESULTS / "cbv_train_l2_extension_12112026/selection/bigcodebench_train_l2_extension.json",
    )
    groups = old | extension
    return direct, source, keys, {key: groups[key].rows["SSS"] for key in keys}


def load_student_transitions(baselines):
    needed = {key for row in baselines.values() for key in row["transition_ids"][:2]}
    paths = sorted(RESULTS.glob("cbv_bench*/cache/transitions.jsonl"))
    paths.append(RESULTS / "cbv_train_l2_extension_12112026/collection/cache/transitions.jsonl")
    transitions = {}
    for path in paths:
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row["transition_id"]
                if key not in needed:
                    continue
                value = (
                    row["output_state_id"],
                    row["downstream_input_tokens"] + row["downstream_output_tokens"],
                    row["downstream_latency_seconds"],
                )
                prior = transitions.get(key)
                if prior and prior[:2] != value[:2]:
                    raise ValueError(f"Conflicting cached Student transitions: {key}")
                transitions[key] = value
    if set(transitions) != needed:
        raise ValueError("Missing cached Student transitions for matched cohort")
    return transitions


def branch_ledger():
    direct, source, keys, baselines = load_trees()
    transitions = load_student_transitions(baselines)
    rows = []
    for key in keys:
        path = source[key]
        tree = json.loads(path.read_text())
        baseline = baselines[key]
        cached = [transitions[key] for key in baseline["transition_ids"][:2]]
        sss_student = baseline["student_input_tokens"] + baseline["student_output_tokens"]
        planner_tokens = sss_student - sum(cost for _, cost, _ in cached)
        planner_seconds = baseline["total_latency_seconds"] - sum(seconds for _, _, seconds in cached)
        if planner_tokens < 0 or planner_seconds < 0:
            raise ValueError(f"Invalid SSS Student usage for {key}")
        recorded = direct[key]
        dataset = tree["dataset"]
        if (
            recorded["dataset"] != dataset
            or bool(baseline["passed"]) != tree["trajectories"]["SSS"]["passed"]
        ):
            raise ValueError(f"Task identity or baseline outcome differs for {key}")
        common = {"task_key": key, "dataset": dataset, "full8_source": str(path.relative_to(ROOT))}
        teacher_only = int(recorded["teacher_total_tokens"])
        if teacher_only != int(recorded["teacher_input_tokens"]) + int(recorded["teacher_output_tokens"]):
            raise ValueError(f"Direct Solve token mismatch for {key}")
        rows.append(
            {
                **common,
                "method": "Direct Solve",
                "sequence": "",
                "passed": int(recorded["passed"] == "True"),
                "old_passed": "",
                "student_tokens": 0,
                "teacher_tokens": teacher_only,
                "total_tokens": teacher_only,
                "thinking_tokens": int(recorded["reasoning_tokens"]),
                "teacher_calls": 1,
                "student_seconds": 0.0,
                "teacher_seconds": float(recorded["teacher_latency_seconds"]),
                "direct_response_status": recorded["teacher_status"],
            }
        )
        routes = []
        for sequence in SEQUENCES:
            student = planner_tokens
            student_seconds = planner_seconds
            for prefix, (state, tokens, seconds) in zip((sequence[:1], sequence[:2]), cached, strict=True):
                edge = tree["edges"][prefix]["downstream"]
                if edge["source"] == "old_qwen25_sss_cache":
                    if edge["invocation_id"] != f"cached:{state}":
                        raise ValueError(f"Cached Student state mismatch for {key} / {prefix}")
                else:
                    tokens = edge["input_tokens"] + edge["output_tokens"]
                    seconds = edge["latency_seconds"]
                student += tokens
                student_seconds += seconds
            route = tree["trajectories"][sequence]
            teacher = route["teacher_input_tokens"] + route["teacher_output_tokens"]
            if teacher != route["teacher_total_tokens"] or route["teacher_calls"] != sequence.count("V"):
                raise ValueError(f"Teacher token or call mismatch for {key} / {sequence}")
            routes.append(
                {
                    **common,
                    "method": sequence,
                    "sequence": sequence,
                    "passed": int(route["passed"]),
                    "old_passed": int(tree["old_trajectories"][sequence]["passed"]),
                    "student_tokens": student,
                    "teacher_tokens": teacher,
                    "total_tokens": student + teacher,
                    "thinking_tokens": route["teacher_reasoning_tokens"],
                    "teacher_calls": route["teacher_calls"],
                    "student_seconds": student_seconds,
                    "teacher_seconds": route["teacher_latency_seconds"],
                    "direct_response_status": "",
                }
            )
        if routes[0]["student_tokens"] != sss_student:
            raise ValueError(f"Reconstructed SSS token mismatch for {key}")
        rows.extend(routes)
        best = min(
            (row for row in routes if row["passed"]),
            key=lambda row: (row["teacher_tokens"], row["teacher_calls"]),
            default=routes[0],
        )
        rows.append(dict(best, method="Oracle", old_passed=int(any(row["old_passed"] for row in routes))))
    for row in rows:
        row["llm_seconds"] = row["student_seconds"] + row["teacher_seconds"]
    return rows


def measures(rows):
    keys = sorted(row["task_key"] for row in rows if row["method"] == "SSS")
    lookup = {(row["task_key"], row["method"]): row for row in rows}
    dataset = np.asarray([lookup[key, "SSS"]["dataset"] for key in keys])
    datasets = sorted(set(dataset))
    if Counter(dataset) != {"bigcodebench": 312, "humaneval": 94, "livecodebench": 94}:
        raise ValueError("Unexpected benchmark composition for matched cohort")
    y = {name: np.asarray([lookup[key, name]["passed"] for key in keys]) for name in METHODS}
    rng = np.random.default_rng(42)
    strata = [np.flatnonzero(dataset == name) for name in datasets]
    draws = np.column_stack([rng.choice(index, (10_000, len(index)), replace=True) for index in strata])
    results = []
    for group in ("combined", *datasets):
        chosen = (
            keys
            if group == "combined"
            else [key for key, data in zip(keys, dataset, strict=True) if data == group]
        )
        for method in METHODS:
            records = [lookup[key, method] for key in chosen]
            passed = sum(row["passed"] for row in records)
            lower, upper = (
                100 * np.quantile(y[method][draws].mean(1), [0.025, 0.975])
                if group == "combined"
                else ("", "")
            )
            totals = {
                k: sum(row[k] for row in records)
                for k in (
                    "teacher_calls",
                    "student_tokens",
                    "teacher_tokens",
                    "total_tokens",
                    "thinking_tokens",
                )
            }
            times = [row["llm_seconds"] for row in records]
            results.append(
                {
                    "method": method,
                    "dataset": group,
                    "tasks": len(chosen),
                    "correct": passed,
                    "accuracy_pct": 100 * passed / len(chosen),
                    "accuracy_ci95_low_pct": lower,
                    "accuracy_ci95_high_pct": upper,
                    "qwen25_correct": ""
                    if method == "Direct Solve"
                    else sum(r["old_passed"] for r in records),
                    **totals,
                    "tokens_per_correct": totals["total_tokens"] / passed,
                    "mean_llm_s": float(np.mean(times)),
                    "median_llm_s": float(np.median(times)),
                    "p90_llm_s": float(np.percentile(times, 90)),
                }
            )
    pairs = []
    for baseline in (*SEQUENCES, "Oracle"):
        diff = y["Direct Solve"] - y[baseline]
        low, high = 100 * np.quantile(diff[draws].mean(1), [0.025, 0.975])
        pairs.append(
            {
                "baseline": baseline,
                "direct_minus_baseline_pp": 100 * diff.mean(),
                "ci95_low_pp": low,
                "ci95_high_pp": high,
                "direct_only": int(np.sum(diff == 1)),
                "baseline_only": int(np.sum(diff == -1)),
                "both_correct": int(np.sum(y["Direct Solve"] & y[baseline])),
                "both_fail": int(np.sum((y["Direct Solve"] == 0) & (y[baseline] == 0))),
            }
        )

    effects = []
    for index in range(3):
        for actions in product("SV", repeat=2):
            skip = "".join((*actions[:index], "S", *actions[index:]))
            verify = "".join((*actions[:index], "V", *actions[index:]))
            diff = y[verify] - y[skip]
            effects.append(
                {
                    "checkpoint": index + 1,
                    "other_actions": "/".join(actions),
                    "skip_sequence": skip,
                    "verify_sequence": verify,
                    "helpful": int(np.sum(diff > 0)),
                    "harmful": int(np.sum(diff < 0)),
                    "no_change": int(np.sum(diff == 0)),
                    "net_gain_pp": 100 * diff.mean(),
                }
            )
    catalog = [
        {
            "task_key": key,
            "dataset": lookup[key, "SSS"]["dataset"],
            "full8_source": lookup[key, "SSS"]["full8_source"],
        }
        for key in keys
    ]
    return results, pairs, effects, catalog


def save_figure(figure, name):
    figure.get_layout_engine().set(w_pad=0.08, h_pad=0.1)
    figure.savefig(FIGURES / f"{name}.pdf")
    figure.savefig(FIGURES / f"{name}.jpg", dpi=145, pil_kwargs={"quality": 88, "optimize": True})
    plt.close(figure)


def accuracy_cost_figure(results):
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11.5, 6), sharey=True, layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]}
    )
    figure.suptitle("Accuracy and token cost on the same 500 tasks", fontsize=17, weight="bold")
    for i, row in enumerate(results):
        name = row["method"]
        c = COLORS.get(name, BASE)
        acc = row["accuracy_pct"]
        err = [[acc - row["accuracy_ci95_low_pct"]], [row["accuracy_ci95_high_pct"] - acc]]
        left.errorbar(acc, i, xerr=err, color=c, fmt="D" if name == "Oracle" else "o", capsize=3, ms=6)
        left.text(
            row["accuracy_ci95_high_pct"] + 0.7,
            i,
            f"{acc:.1f}%",
            va="center",
            color=c,
            weight="bold" if name in COLORS else "normal",
            fontsize=10,
        )
        student, teacher = row["student_tokens"] / 1e6, row["teacher_tokens"] / 1e6
        right.barh(i, student, height=0.59, color="#AAC5E2", linewidth=0)
        right.barh(i, teacher, height=0.59, left=student, color="#2B557E" if name != "Oracle" else "#BA7933")
        right.text(student + teacher + 0.13, i, f"{student + teacher:.2f}", va="center", fontsize=9, color=c)
    left.set(
        yticks=range(len(results)),
        yticklabels=[r["method"] for r in results],
        xlim=(32, 82),
        ylim=(len(results) - 0.35, -0.7),
        xlabel="Correct tasks (%)",
        title="(a) Accuracy and 95% CI",
    )
    for label, name in zip(left.get_yticklabels(), METHODS, strict=True):
        label.set_color(COLORS.get(name, BASE))
        if name in COLORS:
            label.set_weight("bold")
    right.set(xlim=(0, 10.0), xlabel="Tokens (millions)", title="(b) Student and Teacher cost")
    right.legend(
        handles=[
            Patch(color="#AAC5E2", label="Student"),
            Patch(color="#2B557E", label="Teacher"),
            Patch(color="#BA7933", label="Oracle-selected Teacher"),
        ],
        frameon=False,
        loc="upper right",
        ncol=1,
    )
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#DAE2EB", linewidth=0.75)
        ax.set_axisbelow(True)
    save_figure(figure, "01_accuracy_cost")


def checkpoint_figure(effects):
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11.6, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1, 1.55]}
    )
    figure.suptitle(
        "Verification gain depends on the checkpoint and the other actions", fontsize=16, weight="bold"
    )
    solo = [row for row in effects if row["other_actions"] == "S/S"]
    y = np.arange(3)
    helpful = np.asarray([row["helpful"] for row in solo])
    harmful = np.asarray([row["harmful"] for row in solo])
    left.barh(y, helpful, height=0.55, color="#077869", label="Wrong → correct")
    left.barh(y, -harmful, height=0.55, color="#BD4D41", label="Correct → wrong")
    left.axvline(0, color=INK, lw=0.75)
    for i, (good, bad) in enumerate(zip(helpful, harmful, strict=True)):
        left.text(good + 3, i, f"+{good}", ha="left", va="center", color="#077869", weight="bold")
        left.text(-bad - 3, i, f"−{bad}", ha="right", va="center", color="#98362F", weight="bold")
    labels = ["CP1 Planner", "CP2 Coder", "CP3 Reviewer"]
    left.set(
        yticks=y,
        yticklabels=labels,
        ylim=(2.6, -0.6),
        xlim=(-55, 145),
        xticks=[-40, 0, 40, 80, 120],
        xlabel="Tasks changing outcome relative to SSS",
        title="(a) Verify at one checkpoint",
    )
    left.spines[["top", "right", "left"]].set_visible(False)
    left.tick_params(axis="y", length=0)
    left.grid(axis="x", color="#DAE2EB", linewidth=0.75)
    left.set_axisbelow(True)
    grid = np.asarray([row["net_gain_pp"] for row in effects]).reshape(3, 4)
    heat = right.imshow(grid, cmap="RdBu", vmin=-25, vmax=25, aspect="auto")
    for i, gain in enumerate(grid.ravel()):
        right.text(
            i % 4,
            i // 4,
            f"{gain:+.1f}",
            ha="center",
            va="center",
            color="white" if abs(gain) >= 15 else INK,
            fontsize=12,
            weight="bold",
        )
    right.set(
        xticks=range(4),
        xticklabels=["S / S", "S / V", "V / S", "V / V"],
        yticks=range(3),
        yticklabels=["CP1", "CP2", "CP3"],
        xlabel="Actions at the other checkpoints, in order",
        title="(b) Gain from adding Verify (pp)",
    )
    right.tick_params(length=0)
    for spine in right.spines.values():
        spine.set_visible(False)
    figure.colorbar(heat, ax=right, shrink=0.8, ticks=[-25, 0, 25], pad=0.03, label="Accuracy gain (pp)")
    save_figure(figure, "02_checkpoint_gain")


def agreement_figure(results, pairs):
    pair = next(row for row in pairs if row["baseline"] == "SSV")
    oracle = next(row for row in results if row["method"] == "Oracle")
    sss = next(row for row in results if row["method"] == "SSS")
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(10.8, 4.25), layout="constrained", gridspec_kw={"width_ratios": [1, 1.4]}
    )
    figure.suptitle("Where direct solving and verification succeed", fontsize=17, weight="bold")
    counts = ((pair["both_correct"], pair["direct_only"]), (pair["baseline_only"], pair["both_fail"]))
    tile_colors = (("#DDEFE8", "#83C8B5"), ("#9BB9EC", "#E8EDF3"))
    for i, line in enumerate(counts):
        for j, count in enumerate(line):
            left.add_patch(plt.Rectangle((j - 0.49, i - 0.49), 0.98, 0.98, facecolor=tile_colors[i][j]))
            left.text(j, i, str(count), ha="center", va="center", fontsize=23, weight="bold", color=INK)
    left.set(
        xlim=(-0.5, 1.5),
        ylim=(1.5, -0.5),
        xticks=(0, 1),
        xticklabels=("Pass", "Fail"),
        yticks=(0, 1),
        yticklabels=("Pass", "Fail"),
        xlabel="CP3-only (SSV)",
        ylabel="Teacher-only",
        title="(a) Paired outcomes",
    )
    left.tick_params(length=0)
    counts = (sss["correct"], oracle["correct"] - sss["correct"], oracle["tasks"] - oracle["correct"])
    names = ("Already correct\nwith SSS", "Rescued by a\nVerify branch", "All 8 paths\nfailed")
    colors = ("#5A70AA", "#077869", "#DBE2EA")
    start = 0
    for count, label, color in zip(counts, names, colors, strict=True):
        right.barh(0, count, left=start, height=0.45, color=color)
        right.text(
            start + count / 2,
            0,
            f"{count}",
            ha="center",
            va="center",
            fontsize=19,
            weight="bold",
            color=INK if color == "#DBE2EA" else "white",
        )
        right.text(start + count / 2, 0.39, label, ha="center", va="center", color=INK, fontsize=10)
        start += count
    right.set(
        xlim=(0, oracle["tasks"]),
        ylim=(-0.68, 0.70),
        xticks=[0, 100, 200, 300, 400, 500],
        yticks=[],
        xlabel="Tasks",
        title="(b) Coverage of the Full-8 tree",
    )
    for ax in (left, right):
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    save_figure(figure, "03_outcome_complementarity")


def main():
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titleweight": "semibold",
        }
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    rows = branch_ledger()
    results, pairs, effects, catalog = measures(rows)
    write_csv(TABLES / "task_manifest.csv", catalog)
    write_csv(TABLES / "task_results.csv", rows)
    write_csv(TABLES / "policy_summary.csv", results)
    write_csv(TABLES / "direct_solve_paired_differences.csv", pairs)
    write_csv(TABLES / "checkpoint_effects.csv", effects)
    combined = [row for row in results if row["dataset"] == "combined"]
    accuracy_cost_figure(combined)
    checkpoint_figure(effects)
    agreement_figure(combined, pairs)
    digest = hashlib.sha256("\n".join(row["task_key"] for row in catalog).encode()).hexdigest()
    print(f"Wrote {len(rows)} ledger rows over {len(catalog)} tasks. Cohort SHA-256: {digest}")


if __name__ == "__main__":
    main()
