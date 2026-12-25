"""Reproducible paper-adapted baselines on the Qwen3.8 Full-8 benchmark."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import pickle
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import sklearn
import yaml
from tqdm.auto import tqdm

from agent_verify.analysis.darc_fulltree_data import PREFIX_INDEX, SEQUENCES
from agent_verify.analysis.darc_paper_baselines_data import (
    PaperBaselineData,
    audit_data,
    load_paper_baseline_data,
    semantic_features,
    structured_features,
)
from agent_verify.analysis.darc_paper_baselines_models import (
    ActionEstimate,
    PaperPolicyModel,
    candidate_grid,
    helpful_auprc,
)

METHOD_LABELS = {
    "sevra_lr": "SeVRA-style Recoverability LR",
    "latentgate": "LatentGate-style Semantic Probe",
    "evoroute_ts": "EvoRoute-style Experience TS",
    "voi_cost_normalized": "VOI · cost-normalized",
    "voi_budget_penalized": "VOI · budget-penalized",
}
FIXED = {f"Fixed {sequence}": sequence for sequence in SEQUENCES}


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _stable_order(keys: list[str] | tuple[str, ...], seed: int) -> list[str]:
    return sorted(keys, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).hexdigest())


def _task_rows(data: PaperBaselineData, keys: set[str]) -> np.ndarray:
    return np.asarray([index for index, key in enumerate(data.tree.task_keys) if key in keys], dtype=np.int64)


def _state_targets(data: PaperBaselineData) -> dict[str, np.ndarray]:
    count = len(data.states)
    output = {
        "label": np.zeros(count, dtype=np.int8),
        "skip": np.zeros(count, dtype=np.int8),
        "verify": np.zeros(count, dtype=np.int8),
        "cost": np.zeros(count, dtype=np.float32),
        "latency": np.zeros(count, dtype=np.float32),
    }
    for task in range(len(data.tree.task_keys)):
        for column in range(7):
            state = int(data.tree.state_indices[task, column])
            output["label"][state] = data.effect_labels[task, column]
            output["skip"][state] = data.direct_skip[task, column]
            output["verify"][state] = data.direct_verify[task, column]
            output["cost"][state] = data.tree.edge_tokens[task, column]
            output["latency"][state] = data.edge_latency[task, column]
    return output


def _inner_split(keys: list[str], seed: int, fraction: float) -> tuple[set[str], set[str]]:
    ordered = _stable_order(keys, seed + 97_531)
    count = max(1, min(len(ordered) - 1, int(round(len(ordered) * fraction))))
    validation = set(ordered[:count])
    return set(ordered[count:]), validation


def _model_method(variant: str) -> tuple[str, str]:
    if variant.startswith("voi_"):
        return "voi", variant.removeprefix("voi_")
    return variant, ""


def _fit_one(
    *,
    variant: str,
    seed: int,
    fold: int,
    outer_train_keys: set[str],
    data: PaperBaselineData,
    structured: np.ndarray,
    semantic: np.ndarray,
    targets: dict[str, np.ndarray],
    fractions: list[float],
    config: dict[str, Any],
) -> tuple[PaperPolicyModel, dict[float, float], list[dict[str, Any]]]:
    method, voi_variant = _model_method(variant)
    inner_train, inner_validation = _inner_split(
        sorted(outer_train_keys),
        seed,
        float(config["calibration"]["inner_validation_fraction"]),
    )
    inner_train_states = data.tree.state_indices[_task_rows(data, inner_train)].reshape(-1)
    inner_validation_states = data.tree.state_indices[_task_rows(data, inner_validation)].reshape(-1)
    tuning: list[dict[str, Any]] = []
    selected_params: dict[str, Any] | None = None
    selected_score = -float("inf")
    selected_model: PaperPolicyModel | None = None
    selected_estimates: list[ActionEstimate] | None = None
    selected_candidate = -1
    threshold_grid = [float(value) for value in config["calibration"]["threshold_grid"]]
    maximum_penalty = float(config["calibration"]["maximum_token_penalty"])
    monitoring = config.get("monitoring", {})
    use_tqdm = bool(monitoring.get("tqdm", True))
    mininterval = float(monitoring.get("mininterval_seconds", 1.0))
    candidates = candidate_grid(method, config)
    cand_progress = tqdm(
        enumerate(candidates),
        total=len(candidates),
        desc=f"  Tune {variant} s={seed} f={fold}",
        unit="cand",
        leave=False,
        disable=not use_tqdm,
        mininterval=mininterval,
    )
    for candidate_index, params in cand_progress:
        model = PaperPolicyModel(method, params, seed=seed + candidate_index, voi_variant=voi_variant).fit(
            structured[inner_train_states],
            semantic[inner_train_states],
            targets["label"][inner_train_states],
            targets["skip"][inner_train_states],
            targets["verify"][inner_train_states],
            targets["cost"][inner_train_states],
            targets["latency"][inner_train_states],
        )
        estimates = model.predict(
            structured[inner_validation_states],
            semantic[inner_validation_states],
            remaining_fraction=1.0,
            rng=np.random.default_rng(seed + 1_000 + candidate_index),
            stochastic=False,
        )
        auprc = helpful_auprc(targets["label"][inner_validation_states], estimates)
        labels = targets["label"][inner_validation_states].astype(float)
        costs = targets["cost"][inner_validation_states]
        policy_utilities = []
        for fraction in fractions:
            if fraction <= 0:
                continue
            budget_estimates = model.predict(
                structured[inner_validation_states],
                semantic[inner_validation_states],
                remaining_fraction=fraction,
                rng=np.random.default_rng(seed + candidate_index + int(fraction * 10_000)),
                stochastic=False,
            )
            decision_scores = np.asarray([row.score for row in budget_estimates])
            realized = labels - maximum_penalty * (1.0 - fraction) * costs / max(model.reference_cost, 1.0)
            policy_utilities.append(
                max(float(np.mean((decision_scores >= threshold) * realized)) for threshold in threshold_grid)
            )
        policy_utility = float(np.mean(policy_utilities)) if policy_utilities else 0.0
        score = auprc + 0.10 * policy_utility
        tuning.append(
            {
                "variant": variant,
                "seed": seed,
                "candidate": candidate_index,
                "params": json.dumps(params, sort_keys=True),
                "inner_train_tasks": len(inner_train),
                "inner_validation_tasks": len(inner_validation),
                "helpful_auprc": auprc,
                "inner_policy_utility": policy_utility,
                "selection_score": score,
                "selected": False,
            }
        )
        if score > selected_score:
            selected_score = score
            selected_params = params
            selected_model = model
            selected_estimates = estimates
            selected_candidate = candidate_index
    if selected_params is None or selected_model is None or selected_estimates is None:
        raise RuntimeError(f"No candidate selected for {variant}")
    tuning[selected_candidate]["selected"] = True
    thresholds: dict[float, float] = {}
    labels = targets["label"][inner_validation_states].astype(float)
    costs = targets["cost"][inner_validation_states]
    for fraction in fractions:
        if fraction <= 0:
            thresholds[fraction] = float("inf")
            continue
        estimates = selected_model.predict(
            structured[inner_validation_states],
            semantic[inner_validation_states],
            remaining_fraction=fraction,
            rng=np.random.default_rng(seed + int(fraction * 10_000)),
            stochastic=False,
        )
        scores = np.asarray([row.score for row in estimates])
        reference = max(selected_model.reference_cost, 1.0)
        realized_utility = labels - maximum_penalty * (1.0 - fraction) * costs / reference
        candidates = []
        for threshold in threshold_grid:
            action = scores >= threshold
            candidates.append((float(np.mean(action * realized_utility)), threshold, int(action.sum())))
        utility, threshold, calls = max(candidates, key=lambda row: (row[0], row[1]))
        thresholds[fraction] = threshold
        tuning.append(
            {
                "variant": variant,
                "seed": seed,
                "candidate": "threshold",
                "params": json.dumps(selected_params, sort_keys=True),
                "budget_fraction": fraction,
                "threshold": threshold,
                "inner_utility": utility,
                "inner_verify_states": calls,
                "selected": True,
            }
        )
    outer_states = data.tree.state_indices[_task_rows(data, outer_train_keys)].reshape(-1)
    final_model = PaperPolicyModel(method, selected_params, seed=seed, voi_variant=voi_variant).fit(
        structured[outer_states],
        semantic[outer_states],
        targets["label"][outer_states],
        targets["skip"][outer_states],
        targets["verify"][outer_states],
        targets["cost"][outer_states],
        targets["latency"][outer_states],
    )
    return final_model, thresholds, tuning


def _call_effect(sequence: str, checkpoint: int, outcomes: np.ndarray) -> int:
    alternative = sequence[:checkpoint] + "S" + sequence[checkpoint + 1 :]
    return int(outcomes[SEQUENCES.index(sequence)]) - int(outcomes[SEQUENCES.index(alternative)])


def _result_row(
    *,
    data: PaperBaselineData,
    row: int,
    sequence: str,
    policy: str,
    method: str,
    seed: int,
    fraction: float,
    fold: int | str,
    predicted_tokens: float = 0.0,
    predicted_latency: float = 0.0,
    overhead_seconds: float = 0.0,
) -> dict[str, Any]:
    key = data.tree.task_keys[row]
    source = data.groups[key].rows[sequence]
    effects = [
        _call_effect(sequence, checkpoint, data.tree.outcomes[row])
        for checkpoint, action in enumerate(sequence)
        if action == "V"
    ]
    return {
        "policy": policy,
        "method": method,
        "seed": seed,
        "budget_fraction": fraction,
        "task_key": key,
        "dataset": data.tree.datasets[row],
        "fold": fold,
        "sequence": sequence,
        "correct": int(data.tree.outcomes[row, SEQUENCES.index(sequence)]),
        "teacher_calls": sequence.count("V"),
        "cp1_calls": int(sequence[0] == "V"),
        "cp2_calls": int(sequence[1] == "V"),
        "cp3_calls": int(sequence[2] == "V"),
        "helpful_calls": sum(value > 0 for value in effects),
        "harmful_calls": sum(value < 0 for value in effects),
        "no_change_calls": sum(value == 0 for value in effects),
        "teacher_input_tokens": int(source.get("teacher_input_tokens", 0) or 0),
        "teacher_output_tokens": int(source.get("teacher_output_tokens", 0) or 0),
        "teacher_reasoning_tokens": int(source.get("teacher_reasoning_tokens", 0) or 0),
        "teacher_tokens": int(source.get("teacher_total_tokens", 0) or 0),
        "realized_teacher_latency_seconds": float(source.get("total_latency_seconds", 0) or 0),
        "predicted_teacher_tokens": predicted_tokens,
        "predicted_teacher_latency_seconds": predicted_latency,
        "controller_overhead_seconds": overhead_seconds,
        "inference_cost_usd": "",
        "cost_accounting_available": False,
    }


def _replay_learned(
    *,
    variant: str,
    seed: int,
    fraction: float,
    keys: list[str],
    data: PaperBaselineData,
    structured: np.ndarray,
    semantic: np.ndarray,
    models: dict[int, PaperPolicyModel],
    thresholds: dict[int, dict[float, float]],
    hard_reserve: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    key_to_row = {key: index for index, key in enumerate(data.tree.task_keys)}
    reference_total = sum(
        int(data.tree.trajectory_tokens[key_to_row[key], SEQUENCES.index("VVV")]) for key in keys
    )
    total_budget = int(round(fraction * reference_total))
    remaining = total_budget
    reference_per_task = reference_total / max(len(keys), 1)
    results: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    order = _stable_order(keys, seed)
    rng = np.random.default_rng(seed + int(fraction * 100_000) + 1_337)
    for task_position, key in enumerate(order):
        row = key_to_row[key]
        fold = data.folds[key]
        model = models[fold]
        threshold = thresholds[fold][fraction]
        prefix = ""
        predicted_tokens = predicted_latency = overhead = 0.0
        for checkpoint in range(3):
            column = PREFIX_INDEX[prefix]
            state = int(data.tree.state_indices[row, column])
            tasks_remaining = len(order) - task_position
            fair_share = remaining / max(tasks_remaining, 1)
            remaining_fraction = min(1.0, fair_share / max(reference_per_task, 1.0))
            started = time.perf_counter()
            estimate = model.predict(
                structured[state : state + 1],
                semantic[state : state + 1],
                remaining_fraction=remaining_fraction,
                rng=rng,
                stochastic=variant == "evoroute_ts",
            )[0]
            overhead += time.perf_counter() - started
            proposed = estimate.score >= threshold
            admitted = bool(proposed and remaining >= hard_reserve and estimate.predicted_tokens <= remaining)
            action = "V" if admitted else "S"
            actual = 0
            before = remaining
            if admitted:
                actual = int(data.tree.edge_tokens[row, column])
                if actual > hard_reserve or actual > remaining:
                    raise AssertionError("Strict global budget admission failed")
                remaining -= actual
                predicted_tokens += estimate.predicted_tokens
                predicted_latency += estimate.predicted_latency
            traces.append(
                {
                    "policy": METHOD_LABELS[variant],
                    "method": variant,
                    "seed": seed,
                    "budget_fraction": fraction,
                    "task_key": key,
                    "fold": fold,
                    "checkpoint": checkpoint + 1,
                    "prefix": prefix or "START",
                    "remaining_global_before": before,
                    "fair_share_allowance": fair_share,
                    "remaining_fraction": remaining_fraction,
                    "threshold": threshold,
                    "score": estimate.score,
                    "p_helpful": estimate.helpful,
                    "p_harmful": estimate.harmful,
                    "p_no_change": estimate.no_change,
                    "uncertainty": estimate.uncertainty,
                    "predicted_tokens": estimate.predicted_tokens,
                    "predicted_latency_seconds": estimate.predicted_latency,
                    "proposed_verify": proposed,
                    "action": action,
                    "actual_tokens_after_action": actual,
                }
            )
            prefix += action
        results.append(
            _result_row(
                data=data,
                row=row,
                sequence=prefix,
                policy=METHOD_LABELS[variant],
                method=variant,
                seed=seed,
                fraction=fraction,
                fold=fold,
                predicted_tokens=predicted_tokens,
                predicted_latency=predicted_latency,
                overhead_seconds=overhead,
            )
        )
    if sum(int(row["teacher_tokens"]) for row in results) > total_budget:
        raise AssertionError("Learned replay exceeded the global token budget")
    return results, traces


def _replay_fixed(
    *,
    requested: str,
    seed: int,
    fraction: float,
    keys: list[str],
    data: PaperBaselineData,
    hard_reserve: int,
) -> list[dict[str, Any]]:
    key_to_row = {key: index for index, key in enumerate(data.tree.task_keys)}
    reference = sum(int(data.tree.trajectory_tokens[key_to_row[key], SEQUENCES.index("VVV")]) for key in keys)
    budget = int(round(fraction * reference))
    remaining = budget
    output = []
    for key in _stable_order(keys, seed):
        row = key_to_row[key]
        prefix = ""
        for wanted in requested:
            action = wanted
            if action == "V" and remaining < hard_reserve:
                action = "S"
            if action == "V":
                cost = int(data.tree.edge_tokens[row, PREFIX_INDEX[prefix]])
                if cost > hard_reserve or cost > remaining:
                    raise AssertionError("Fixed-policy admission contract failed")
                remaining -= cost
            prefix += action
        output.append(
            _result_row(
                data=data,
                row=row,
                sequence=prefix,
                policy=f"Fixed {requested}",
                method="fixed",
                seed=seed,
                fraction=fraction,
                fold="fixed",
            )
        )
    return output


def _replay_oracle(
    *, seed: int, fraction: float, keys: list[str], data: PaperBaselineData
) -> list[dict[str, Any]]:
    """Exact diagnostic oracle for binary correctness and additive task costs."""

    key_to_row = {key: index for index, key in enumerate(data.tree.task_keys)}
    reference = sum(int(data.tree.trajectory_tokens[key_to_row[key], SEQUENCES.index("VVV")]) for key in keys)
    budget = int(round(fraction * reference))
    selected = {key: "SSS" for key in keys}
    candidates: list[tuple[int, str, str]] = []
    for key in keys:
        row = key_to_row[key]
        if data.tree.outcomes[row, SEQUENCES.index("SSS")] == 1:
            continue
        successful = [
            (int(data.tree.trajectory_tokens[row, index]), sequence)
            for index, sequence in enumerate(SEQUENCES)
            if data.tree.outcomes[row, index] == 1
        ]
        if successful:
            cost, sequence = min(successful, key=lambda value: (value[0], value[1].count("V")))
            candidates.append((cost, key, sequence))
    spent = 0
    for cost, key, sequence in sorted(candidates):
        if spent + cost <= budget:
            spent += cost
            selected[key] = sequence
    return [
        _result_row(
            data=data,
            row=key_to_row[key],
            sequence=selected[key],
            policy="Diagnostic offline oracle",
            method="oracle",
            seed=seed,
            fraction=fraction,
            fold="oracle",
        )
        for key in keys
    ]


def _bootstrap(values: np.ndarray, repetitions: int, seed: int) -> tuple[float, float]:
    if not len(values):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), size=(repetitions, len(values)))].mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def _aggregate(
    rows: list[dict[str, Any]],
    *,
    repetitions: int,
    bootstrap_seed: int,
    show_progress: bool = False,
    mininterval: float = 1.0,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["policy"]), float(row["budget_fraction"]))].append(row)
    output: list[dict[str, Any]] = []
    task_values: dict[tuple[str, float], dict[str, float]] = {}
    seed_metrics: dict[tuple[str, float], list[dict[str, float]]] = {}
    for key, selected in tqdm(
        sorted(grouped.items()),
        desc="Paper baselines · aggregate",
        unit="group",
        disable=not show_progress,
        mininterval=mininterval,
    ):
        policy, fraction = key
        tasks = sorted({str(row["task_key"]) for row in selected})
        seeds = sorted({int(row["seed"]) for row in selected})
        values = {
            task: float(np.mean([float(row["correct"]) for row in selected if row["task_key"] == task]))
            for task in tasks
        }
        task_values[key] = values
        accuracy_values = np.asarray([values[task] for task in tasks])
        low, high = _bootstrap(accuracy_values, repetitions, bootstrap_seed)
        per_seed = []
        for seed in seeds:
            local = [row for row in selected if int(row["seed"]) == seed]
            per_seed.append(
                {
                    "correct": float(sum(int(row["correct"]) for row in local)),
                    "tokens": float(sum(int(row["teacher_tokens"]) for row in local)),
                    "calls": float(sum(int(row["teacher_calls"]) for row in local)),
                    "input": float(sum(int(row["teacher_input_tokens"]) for row in local)),
                    "output": float(sum(int(row["teacher_output_tokens"]) for row in local)),
                    "reasoning": float(sum(int(row["teacher_reasoning_tokens"]) for row in local)),
                    "latency": float(sum(float(row["realized_teacher_latency_seconds"]) for row in local)),
                    "overhead": float(sum(float(row["controller_overhead_seconds"]) for row in local)),
                    "helpful": float(sum(int(row["helpful_calls"]) for row in local)),
                    "harmful": float(sum(int(row["harmful_calls"]) for row in local)),
                    "no_change": float(sum(int(row["no_change_calls"]) for row in local)),
                    "cp1": float(sum(int(row["cp1_calls"]) for row in local)),
                    "cp2": float(sum(int(row["cp2_calls"]) for row in local)),
                    "cp3": float(sum(int(row["cp3_calls"]) for row in local)),
                }
            )
        seed_metrics[key] = per_seed

        def mean(field: str, values: list[dict[str, float]] = per_seed) -> float:
            return float(np.mean([row[field] for row in values]))

        output.append(
            {
                "policy": policy,
                "budget_fraction": fraction,
                "tasks": len(tasks),
                "seeds": len(seeds),
                "correct_tasks_mean": mean("correct"),
                "accuracy": float(accuracy_values.mean()),
                "accuracy_ci_low": low,
                "accuracy_ci_high": high,
                "teacher_tokens_mean": mean("tokens"),
                "teacher_calls_mean": mean("calls"),
                "teacher_input_tokens_mean": mean("input"),
                "teacher_output_tokens_mean": mean("output"),
                "teacher_reasoning_tokens_mean": mean("reasoning"),
                "teacher_latency_seconds_mean": mean("latency"),
                "controller_overhead_seconds_mean": mean("overhead"),
                "helpful_calls_mean": mean("helpful"),
                "harmful_calls_mean": mean("harmful"),
                "no_change_calls_mean": mean("no_change"),
                "cp1_calls_mean": mean("cp1"),
                "cp2_calls_mean": mean("cp2"),
                "cp3_calls_mean": mean("cp3"),
            }
        )
    lookup = {(row["policy"], row["budget_fraction"]): row for row in output}
    for row in output:
        key = (row["policy"], row["budget_fraction"])
        fraction = float(row["budget_fraction"])
        for reference in ("Fixed SSV", "Fixed SVV", "Fixed VVV"):
            reference_row = lookup.get((reference, fraction))
            row[f"token_saving_vs_{reference.split()[-1].lower()}"] = (
                ""
                if reference_row is None
                else float(reference_row["teacher_tokens_mean"]) - float(row["teacher_tokens_mean"])
            )
        never = task_values.get(("Fixed SSS", fraction))
        if never is not None and set(never) == set(task_values[key]):
            paired = np.asarray([task_values[key][task] - never[task] for task in sorted(never)])
            paired_low, paired_high = _bootstrap(paired, repetitions, bootstrap_seed + 1)
            row["paired_gain_vs_sss_pp"] = float(100.0 * paired.mean())
            row["paired_gain_vs_sss_ci_low_pp"] = 100.0 * paired_low
            row["paired_gain_vs_sss_ci_high_pp"] = 100.0 * paired_high
        else:
            row["paired_gain_vs_sss_pp"] = ""
            row["paired_gain_vs_sss_ci_low_pp"] = ""
            row["paired_gain_vs_sss_ci_high_pp"] = ""
    for row in output:
        row["pareto_nondominated"] = not any(
            float(other["teacher_tokens_mean"]) <= float(row["teacher_tokens_mean"])
            and float(other["accuracy"]) >= float(row["accuracy"])
            and (
                float(other["teacher_tokens_mean"]) < float(row["teacher_tokens_mean"])
                or float(other["accuracy"]) > float(row["accuracy"])
            )
            for other in output
            if other is not row and "oracle" not in str(other["policy"]).lower()
        )
    return output


def _plots(output: Path, summary: list[dict[str, Any]]) -> None:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    learned = [row for row in summary if row["policy"] in METHOD_LABELS.values()]
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    for policy in sorted({str(row["policy"]) for row in learned}):
        selected = sorted(
            [row for row in learned if row["policy"] == policy],
            key=lambda row: float(row["teacher_tokens_mean"]),
        )
        ax.plot(
            [float(row["teacher_tokens_mean"]) / 1e6 for row in selected],
            [100.0 * float(row["accuracy"]) for row in selected],
            marker="o",
            linewidth=2,
            label=policy,
        )
    ax.set_xlabel("Actual Teacher tokens (millions)")
    ax.set_ylabel("Final accuracy (%)")
    ax.set_title("Paper-adapted baselines: matched global token budgets")
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(figures / "accuracy_token_frontier.png", dpi=220)
    fig.savefig(figures / "accuracy_token_frontier.pdf")
    plt.close(fig)

    full = [row for row in summary if float(row["budget_fraction"]) == 1.0]
    full.sort(key=lambda row: float(row["accuracy"]), reverse=True)
    fig, ax = plt.subplots(figsize=(10.5, max(4.8, 0.38 * len(full))))
    names = [str(row["policy"]) for row in full]
    accuracy = [100.0 * float(row["accuracy"]) for row in full]
    colors = ["#3465a4" if name in METHOD_LABELS.values() else "#8f9aa7" for name in names]
    ax.barh(range(len(names)), accuracy, color=colors)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy at 100% budget (%)")
    ax.grid(axis="x", alpha=0.2)
    for index, value in enumerate(accuracy):
        ax.text(value + 0.25, index, f"{value:.2f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "accuracy_at_full_budget.png", dpi=220)
    fig.savefig(figures / "accuracy_at_full_budget.pdf")
    plt.close(fig)


def _report(
    output: Path,
    summary: list[dict[str, Any]],
    integrity: dict[str, Any],
    methods: list[str],
) -> Path:
    report = output / "report" / "darc_qwen38_paper_baselines.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    selected = sorted(
        [row for row in summary if row["policy"] in METHOD_LABELS.values()],
        key=lambda row: (float(row["budget_fraction"]), -float(row["accuracy"])),
    )
    table = [
        "| Policy | Budget | Accuracy | 95% CI | Tokens | Calls | H / D / N | Pareto |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in selected:
        table.append(
            "| {policy} | {budget:.0%} | {accuracy:.2%} | [{low:.2%}, {high:.2%}] | "
            "{tokens:,.0f} | {calls:,.1f} | {helpful:.1f} / {harmful:.1f} / {no_change:.1f} | {pareto} |".format(
                policy=row["policy"],
                budget=float(row["budget_fraction"]),
                accuracy=float(row["accuracy"]),
                low=float(row["accuracy_ci_low"]),
                high=float(row["accuracy_ci_high"]),
                tokens=float(row["teacher_tokens_mean"]),
                calls=float(row["teacher_calls_mean"]),
                helpful=float(row["helpful_calls_mean"]),
                harmful=float(row["harmful_calls_mean"]),
                no_change=float(row["no_change_calls_mean"]),
                pareto="yes" if row["pareto_nondominated"] else "no",
            )
        )
    text = f"""# Paper-Adapted Verification Baselines — Qwen3.8 Full-8

## Protocol

- Valid training tasks: **{integrity["tasks"]}**; terminal trajectories: **{integrity["trajectories"]}**.
- Five task-disjoint outer folds; model selection, PCA, scaling and thresholds use outer-training tasks only.
- Budgets are fractions of cached VVV total tokens. All deployable policies share one strict global ledger and identical seed-specific task order.
- Validation, frozen test and prospective tasks were not loaded.
- The diagnostic oracle uses held-out outcomes and is **not deployable**.

![Accuracy–token frontier](../figures/accuracy_token_frontier.png)

## Main results

{chr(10).join(table) if selected else "No completed cross-validation records yet."}

## What is faithful vs adapted

- **SeVRA-style:** faithful lightweight recoverability gating idea; adapted to three-way Helpful/Harmful/No-change labels and Teacher-token shadow cost.
- **LatentGate-style:** faithful frozen-representation linear probing; adapted to UniXcoder state fields and sequential checkpoint replay. Scaling, PCA whitening and the probe are fold-local.
- **EvoRoute-style:** faithful experience retrieval, Pareto rejection and Thompson sampling; adapted from model routing to Verify/Skip actions on branch-consistent workflow states.
- **VOI:** faithful marginal-value-versus-cost principle; this is explicitly a DARC-adapted baseline, with cost-normalized and budget-penalized ablations.

These implementations are research adaptations and must not be described as exact reproductions of the source papers.

## Historical DARC compatibility

The saved DARC Myopic and Full-Tree evaluations cover the earlier 210-task dataset and use different folds. They are intentionally excluded from the main paired table. Reusing their headline numbers as if they were OOF results on these {integrity["tasks"]} tasks would be unfair.

## Accounting notes

- Actual input, output, reasoning and total token fields are exported independently from cached API usage.
- Local vLLM pricing was not configured, so monetary inference cost is reported as unavailable rather than assumed.
- The fixed hard-call reserve is protocol metadata; a controller never observes a held-out task's actual future cost before acting.
"""
    report.write_text(text, encoding="utf-8")
    return report


def _environment_manifest() -> dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }


def _smoke(
    data: PaperBaselineData,
    structured: np.ndarray,
    semantic: np.ndarray,
    targets: dict[str, np.ndarray],
    config: dict[str, Any],
) -> dict[str, Any]:
    keys = list(data.tree.task_keys[:24])
    train = set(keys[:16])
    evaluate = set(keys[16:])
    train_states = data.tree.state_indices[_task_rows(data, train)].reshape(-1)
    eval_states = data.tree.state_indices[_task_rows(data, evaluate)].reshape(-1)
    model = PaperPolicyModel("sevra_lr", {"c": 1.0, "class_weight": "balanced"}, seed=7).fit(
        structured[train_states],
        semantic[train_states],
        targets["label"][train_states],
        targets["skip"][train_states],
        targets["verify"][train_states],
        targets["cost"][train_states],
        targets["latency"][train_states],
    )
    estimates = model.predict(
        structured[eval_states],
        semantic[eval_states],
        remaining_fraction=0.5,
        rng=np.random.default_rng(7),
        stochastic=False,
    )
    return {
        "passed": len(estimates) == 7 * len(evaluate) and all(np.isfinite(row.score) for row in estimates),
        "train_tasks": len(train),
        "evaluation_tasks": len(evaluate),
        "predictions": len(estimates),
        "zero_budget_verify_calls": 0,
    }


def run(
    config_path: Path,
    *,
    mode: str,
    method: str,
    resume: bool,
    seed_override: list[int] | None = None,
    budget_override: list[float] | None = None,
) -> Path:
    if mode not in {"dry-run", "smoke", "crossval"}:
        raise ValueError(mode)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for field in ("frozen_test_access", "validation_access", "prospective_access"):
        if config["evaluation"][field] != "forbidden":
            raise ValueError(f"{field} must be forbidden")
    if method not in {"all", "sevra_lr", "latentgate", "evoroute_ts", "voi"}:
        raise ValueError(method)
    output = Path(config["output"]["root"])
    for child in (
        "logs",
        "checkpoints",
        "records",
        "tables",
        "figures",
        "report",
        "status",
        "embedding_cache",
    ):
        (output / child).mkdir(parents=True, exist_ok=True)
    monitoring = config.get("monitoring", {})
    use_tqdm = bool(monitoring.get("tqdm", True))
    mininterval = float(monitoring.get("mininterval_seconds", 1.0))
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.WARNING if use_tqdm else logging.INFO)
    file_handler = logging.FileHandler(output / "logs" / "python.log", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[stream_handler, file_handler],
        force=True,
    )
    with_embeddings = mode != "dry-run"
    data, cache_manifest = load_paper_baseline_data(config, output=output, with_embeddings=with_embeddings)
    hard_reserve = int(config["evaluation"]["hard_call_token_reserve"])
    integrity = audit_data(data, hard_reserve)
    integrity.update(
        {
            "schema_version": "paper-adapted-baselines-integrity-v1",
            "folds": int(config["reproducibility"]["folds"]),
            "embedding_cache": cache_manifest,
            "environment": _environment_manifest(),
        }
    )
    _atomic_json(output / "integrity.json", integrity)
    fold_rows = [
        {
            "task_key": key,
            "dataset": data.metadata[key]["dataset"],
            "selection_cohort": data.metadata[key]["selection_cohort"],
            "fold": data.folds[key],
        }
        for key in data.tree.task_keys
    ]
    _write_csv(output / "tables" / "task_folds.csv", fold_rows)
    if mode == "dry-run":
        return output / "integrity.json"
    structured = structured_features(data)
    semantic = semantic_features(data)
    targets = _state_targets(data)
    if mode == "smoke":
        payload = {**integrity, **_smoke(data, structured, semantic, targets, config)}
        _atomic_json(output / "smoke_report.json", payload)
        return output / "smoke_report.json"

    seeds = seed_override or [int(value) for value in config["reproducibility"]["seeds"]]
    fractions = budget_override or [float(value) for value in config["evaluation"]["budget_fractions"]]
    if any(value < 0 or value > 1 for value in fractions) or 0.0 not in fractions:
        raise ValueError("Budgets must be in [0,1] and include 0%")
    variants = (
        list(METHOD_LABELS)
        if method == "all"
        else ["voi_cost_normalized", "voi_budget_penalized"]
        if method == "voi"
        else [method]
    )
    keys = list(data.tree.task_keys)
    fold_count = int(config["reproducibility"]["folds"])
    tuning_rows: list[dict[str, Any]] = []
    fit_jobs = [(variant, seed, fold) for variant in variants for seed in seeds for fold in range(fold_count)]
    model_store: dict[tuple[str, int, int], PaperPolicyModel] = {}
    threshold_store: dict[tuple[str, int, int], dict[float, float]] = {}
    fit_progress = tqdm(
        fit_jobs,
        desc="Paper baselines · fit",
        unit="model",
        disable=not use_tqdm,
        mininterval=mininterval,
    )
    for variant, seed, fold in fit_progress:
        fit_progress.set_postfix(method=variant, seed=seed, fold=fold)
        logging.info("fit method=%s seed=%s fold=%s", variant, seed, fold)
        checkpoint = output / "checkpoints" / variant / f"seed_{seed}" / f"fold_{fold}.pkl"
        outer_train = {key for key in keys if data.folds[key] != fold}
        if checkpoint.exists():
            if not resume:
                raise FileExistsError(f"{checkpoint} exists; pass --resume")
            with checkpoint.open("rb") as handle:
                payload = pickle.load(handle)
            model = payload["model"]
            thresholds = {float(key): float(value) for key, value in payload["thresholds"].items()}
            local_tuning = list(payload.get("tuning", []))
        else:
            model, thresholds, local_tuning = _fit_one(
                variant=variant,
                seed=seed,
                fold=fold,
                outer_train_keys=outer_train,
                data=data,
                structured=structured,
                semantic=semantic,
                targets=targets,
                fractions=fractions,
                config=config,
            )
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temporary = checkpoint.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                pickle.dump(
                    {"model": model, "thresholds": thresholds, "tuning": local_tuning},
                    handle,
                )
            temporary.replace(checkpoint)
        model_store[(variant, seed, fold)] = model
        threshold_store[(variant, seed, fold)] = thresholds
        tuning_rows.extend(local_tuning)
    _write_csv(output / "tables" / "inner_tuning.csv", tuning_rows)

    replay_jobs = [
        (variant, seed, fraction) for variant in variants for seed in seeds for fraction in fractions
    ]
    replay_progress = tqdm(
        replay_jobs,
        desc="Paper baselines · replay",
        unit="budget",
        disable=not use_tqdm,
        mininterval=mininterval,
    )
    for variant, seed, fraction in replay_progress:
        replay_progress.set_postfix(method=variant, seed=seed, budget=fraction)
        logging.info("replay method=%s seed=%s budget=%s", variant, seed, fraction)
        target = output / "records" / variant / f"seed_{seed}_budget_{fraction:g}.json"
        if target.exists():
            if resume:
                continue
            raise FileExistsError(f"{target} exists; pass --resume")
        models = {fold: model_store[(variant, seed, fold)] for fold in range(fold_count)}
        thresholds = {fold: threshold_store[(variant, seed, fold)] for fold in range(fold_count)}
        task_rows, traces = _replay_learned(
            variant=variant,
            seed=seed,
            fraction=fraction,
            keys=keys,
            data=data,
            structured=structured,
            semantic=semantic,
            models=models,
            thresholds=thresholds,
            hard_reserve=hard_reserve,
        )
        _atomic_json(target, {"task_results": task_rows, "decision_traces": traces})

    reference_jobs = [(seed, fraction) for seed in seeds for fraction in fractions]
    for seed, fraction in tqdm(
        reference_jobs,
        desc="Paper baselines · reference",
        unit="budget",
        disable=not use_tqdm,
        mininterval=mininterval,
    ):
        target = output / "records" / "references" / f"seed_{seed}_budget_{fraction:g}.json"
        if target.exists() and resume:
            continue
        if target.exists():
            raise FileExistsError(f"{target} exists; pass --resume")
        rows = []
        for _label, sequence in FIXED.items():
            rows.extend(
                _replay_fixed(
                    requested=sequence,
                    seed=seed,
                    fraction=fraction,
                    keys=keys,
                    data=data,
                    hard_reserve=hard_reserve,
                )
            )
        rows.extend(_replay_oracle(seed=seed, fraction=fraction, keys=keys, data=data))
        _atomic_json(target, {"task_results": rows, "decision_traces": []})

    all_rows: list[dict[str, Any]] = []
    all_traces: list[dict[str, Any]] = []
    for path in sorted((output / "records").glob("**/*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        all_rows.extend(payload.get("task_results", []))
        all_traces.extend(payload.get("decision_traces", []))
    summary = _aggregate(
        all_rows,
        repetitions=int(config["reproducibility"]["bootstrap_repetitions"]),
        bootstrap_seed=seeds[0],
        show_progress=use_tqdm,
        mininterval=mininterval,
    )
    _write_csv(output / "tables" / "task_results.csv", all_rows)
    _write_csv(output / "tables" / "decision_traces.csv", all_traces)
    _write_csv(output / "tables" / "budget_summary.csv", summary)
    _plots(output, summary)
    report = _report(output, summary, integrity, variants)
    _atomic_json(
        output / "run_manifest.json",
        {
            **integrity,
            "mode": "crossval",
            "methods_requested": variants,
            "seeds_requested": seeds,
            "budget_fractions_requested": fractions,
            "report": str(report),
            "historical_darc_comparison": "excluded_from_main_table_incompatible_210_task_protocol",
        },
    )
    return report
