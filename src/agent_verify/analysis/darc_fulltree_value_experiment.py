"""Cache-only runner for the matched 500-task DARC value experiments."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tqdm.auto import tqdm

from agent_verify.analysis.darc_data import EncodedDARC, encode_or_load
from agent_verify.analysis.darc_fulltree_data import SEQUENCES, FullTreeDataset, assert_disjoint_folds
from agent_verify.analysis.darc_fulltree_experiment import (
    _load,
    _reference_budget,
    _task_result,
    _write_csv,
    _write_json,
)
from agent_verify.analysis.darc_fulltree_value import (
    DIRECT,
    LABEL_SCHEMA,
    POLICY_BASELINES,
    TEACHER_ORACLE,
    TOTAL_ORACLE,
    VARIANTS,
    check_shared_prefixes,
    fit_values,
    replay_values,
    select_oracle_trajectories,
    value_predictor,
)
from agent_verify.analysis.darc_fulltree_value_report import write_comparison
from agent_verify.analysis.darc_qwen38_data import assign_stratified_task_folds
from agent_verify.analysis.darc_v04_data import MultiHistoryState


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@dataclass(frozen=True)
class Cohort:
    tree: FullTreeDataset
    states: list[MultiHistoryState]
    folds: dict[str, int]
    accounting: dict[tuple[str, str], dict[str, str]]
    direct: dict[str, dict[str, str]]
    seeds: tuple[int, ...]
    budgets: dict[float, int]
    hard_reserve: int


def _read_cohort(protocol: dict[str, Any], sources: dict[str, Any]) -> Cohort:
    for name in ("frozen_test_access", "validation_access", "prospective_access"):
        if protocol["evaluation"][name] != "forbidden":
            raise ValueError(f"{name} must be forbidden")
    groups, metadata, states, _, tree = _load(protocol)
    if len(tree.task_keys) != 500:
        raise ValueError("The Value Learning experiment is pinned to the original matched 500 tasks")
    check_shared_prefixes(groups)
    repro = protocol["reproducibility"]
    folds = assign_stratified_task_folds(metadata, folds=int(repro["folds"]), seed=int(repro["fold_seed"]))
    baseline_root = Path(sources["policy_baseline_root"])
    saved = _csv(baseline_root / "tables/task_folds.csv")
    saved_folds = {row["task_key"]: int(row["fold"]) for row in saved}
    assert_disjoint_folds(tree.task_keys, folds, 5)
    if folds != saved_folds or len(saved) != len(folds):
        raise ValueError("Fold assignment differs from the completed Qwen3 policy run")
    manifest = json.loads((baseline_root / "run_manifest.json").read_text(encoding="utf-8"))
    seeds = tuple(int(seed) for seed in repro["seeds"])
    fractions = tuple(float(fraction) for fraction in protocol["evaluation"]["budget_fractions"])
    if (
        len(set(seeds)) != 3
        or list(seeds) != manifest["seeds"]
        or list(fractions) != manifest["budget_fractions"]
    ):
        raise ValueError("Seeds or budget levels differ from the completed Qwen3 policy run")
    if not protocol["crossval"]["fold_local_reference_budget"]:
        raise ValueError("Value Learning expects the original fold-local normalization")

    accounting, direct = {}, {}
    for row in _csv(Path(sources["accounting_csv"])):
        if row["method"] == "Oracle":
            continue  # The historical oracle duplicates a selected Full-8 trajectory.
        key = row["task_key"]
        if key not in metadata or row["dataset"] != metadata[key]["dataset"]:
            raise ValueError(f"Token ledger refers to an unmatched task or benchmark: {key}")
        if Path(row["full8_source"]).resolve() != Path(metadata[key]["checkpoint_path"]).resolve():
            raise ValueError(f"Token ledger uses a different Full-8 checkpoint for {key}")
        teacher, student, total = (
            int(row[name]) for name in ("teacher_tokens", "student_tokens", "total_tokens")
        )
        if min(teacher, student) < 0 or teacher + student != total:
            raise ValueError(f"Invalid combined token accounting for {key}")
        if row["method"] == "Direct Solve":
            if key in direct or student != 0 or int(row["passed"]) not in (0, 1):
                raise ValueError(f"Invalid or duplicate Direct Solve record for {key}")
            direct[key] = row
        else:
            branch = row["sequence"]
            if (
                (key, branch) in accounting
                or branch not in SEQUENCES
                or row["method"] != branch
                or int(row["teacher_calls"]) != branch.count("V")
            ):
                raise ValueError(f"Invalid or duplicate trajectory accounting for {key} / {branch}")
            accounting[key, branch] = row
    for i, key in enumerate(tree.task_keys):
        for j, sequence in enumerate(SEQUENCES):
            row = accounting[key, sequence]
            if (
                int(row["passed"]) != tree.outcomes[i, j]
                or int(row["teacher_tokens"]) != tree.trajectory_tokens[i, j]
            ):
                raise ValueError(f"Outcome or Teacher cost is inconsistent for {key} / {sequence}")
    reference = int(sources["direct_solve_reference_tokens"])
    budgets = {f: int(round(f * _reference_budget(tree) * len(tree.task_keys))) for f in fractions}
    if (
        set(direct) != set(tree.task_keys)
        or sum(int(row["total_tokens"]) for row in direct.values()) != reference
    ):
        raise ValueError("Direct Solve reference does not cover the cohort or match 1,917,049 tokens")
    if reference != 1_917_049 or reference not in budgets.values():
        raise ValueError("Original budget levels must include the matched Direct Solve cap")
    hard_reserve = int(protocol["evaluation"]["hard_call_token_reserve"])
    if hard_reserve <= 0 or int(tree.edge_tokens.max()) > hard_reserve:
        raise ValueError("The original hard reserve must cover every recorded Verify call")
    return Cohort(tree, states, folds, accounting, direct, seeds, budgets, hard_reserve)


def _embedding_cache(
    cohort: Cohort, protocol: dict[str, Any], baseline_root: Path
) -> tuple[EncodedDARC, dict[str, Any]]:
    config = protocol["semantic_encoder"]
    if config["model_id"] != "Qwen/Qwen3-Embedding-0.6B" or config.get("pooling") != "last_token":
        raise ValueError("The original frozen Qwen3 embedding with last-token pooling is required")
    cache_dir = baseline_root / "embedding_cache"
    if not cache_dir.is_dir():
        raise FileNotFoundError(cache_dir)
    encoded, manifest = encode_or_load(
        [state.encoder_example for state in cohort.states],
        split=protocol["data"]["embedding_cache_split"],
        config=config,
        cache_dir=cache_dir,
        require_cache=True,
    )
    source = json.loads((baseline_root / "run_manifest.json").read_text(encoding="utf-8"))["embedding_cache"]
    for field in ("encoder_signature", "feature_fingerprint", "embedding_dimension"):
        if source[field] != manifest[field]:
            raise ValueError(f"Embedding cache differs from the baseline run: {field}")
    return encoded, manifest


def _add_cost(row: dict[str, Any], cohort: Cohort, basis: str = "teacher") -> dict[str, Any]:
    source = cohort.accounting[str(row["task_key"]), str(row["sequence"])]
    fraction = float(row["budget_fraction"])
    teacher = int(source["teacher_tokens"])
    if teacher != int(row["teacher_tokens"]) or int(source["passed"]) != int(row["correct"]):
        raise ValueError(f"Policy trace differs from the matched Full-8 ledger for {row['task_key']}")
    counts = {
        key: int(row[key])
        for key in (
            "correct",
            "teacher_tokens",
            "teacher_calls",
            "cp1_calls",
            "cp2_calls",
            "cp3_calls",
            "helpful_calls",
            "harmful_calls",
            "no_change_calls",
        )
    }
    return {
        **row,
        **counts,
        "seed": int(row["seed"]),
        "budget_fraction": fraction,
        "budget_basis": basis,
        "budget_tokens": cohort.budgets[fraction],
        "student_tokens": int(source["student_tokens"]),
        "total_tokens": int(source["total_tokens"]),
    }


def _offline_oracles(cohort: Cohort) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tree = cohort.tree
    total_tokens = np.asarray(
        [[int(cohort.accounting[key, seq]["total_tokens"]) for seq in SEQUENCES] for key in tree.task_keys]
    )
    results, feasibility = [], []
    for basis, metric, costs in (
        ("teacher", TEACHER_ORACLE, tree.trajectory_tokens.astype(np.int64)),
        ("total", TOTAL_ORACLE, total_tokens),
    ):
        for fraction, cap in cohort.budgets.items():
            selected, spend = select_oracle_trajectories(tree.outcomes, costs, cap)
            indices = np.arange(len(tree.task_keys))
            correct = int(tree.outcomes[indices, selected].sum()) if selected is not None else None
            feasibility.append(
                {
                    "policy": metric,
                    "budget_basis": basis,
                    "budget_fraction": fraction,
                    "budget_tokens": cap,
                    "feasible": selected is not None,
                    "minimum_complete_cost": int(costs.min(axis=1).sum()),
                    "spent_tokens": spend if selected is not None else None,
                    "correct_tasks": correct,
                    "accuracy_pct": 100 * correct / len(tree.task_keys) if correct is not None else None,
                    "teacher_tokens": (
                        int(tree.trajectory_tokens[indices, selected].sum()) if selected is not None else None
                    ),
                    "total_tokens": int(total_tokens[indices, selected].sum())
                    if selected is not None
                    else None,
                }
            )
            if selected is None:
                continue
            for seed in cohort.seeds:
                for row, col in enumerate(selected):
                    key = tree.task_keys[row]
                    result = _task_result(
                        policy=metric,
                        variant="oracle",
                        seed=seed,
                        fraction=fraction,
                        task_key=key,
                        dataset=tree.datasets[row],
                        sequence=SEQUENCES[col],
                        tree=tree,
                        row=row,
                        fold=cohort.folds[key],
                    )
                    results.append(_add_cost(result, cohort, basis))
    return results, feasibility


def _baseline_rows(cohort: Cohort, root: Path) -> Iterable[dict[str, Any]]:
    for row in _csv(root / "tables/deterministic_task_results.csv"):
        if row["policy"] not in POLICY_BASELINES:
            continue
        label = POLICY_BASELINES[row["policy"]]
        if label != "Fixed CP3" and int(row["fold"]) != cohort.folds[row["task_key"]]:
            raise ValueError("Stored Qwen3 policy has a different evaluation fold")
        yield _add_cost({**row, "policy": label}, cohort)
    for fraction, cap in cohort.budgets.items():
        for seed in cohort.seeds:
            for key, row in cohort.direct.items():
                yield {
                    "policy": DIRECT,
                    "variant": "reference",
                    "seed": seed,
                    "budget_fraction": fraction,
                    "budget_basis": "teacher",
                    "budget_tokens": cap,
                    "task_key": key,
                    "dataset": row["dataset"],
                    "fold": cohort.folds[key],
                    "sequence": "Direct Solve",
                    "correct": int(row["passed"]),
                    "teacher_tokens": int(row["teacher_tokens"]),
                    "student_tokens": 0,
                    "total_tokens": int(row["total_tokens"]),
                    "teacher_calls": int(row["teacher_calls"]),
                }


def _evaluate(
    cohort: Cohort,
    protocol: dict[str, Any],
    encoded: EncodedDARC,
    *,
    variant: str,
    output: Path,
    device: str,
    resume: bool,
    experiment_id: str,
    cost_weight: float,
) -> None:
    repro = protocol["reproducibility"]
    params = protocol["model"]
    results, traces, history = [], [], []
    for seed in tqdm(cohort.seeds, desc=variant, unit="seed"):
        predictors, references = {}, {}
        for fold in sorted(set(cohort.folds.values())):
            train = cohort.tree.subset(
                [i for i, key in enumerate(cohort.tree.task_keys) if cohort.folds[key] != fold]
            )
            checkpoint = fit_values(
                variant=variant,
                train_tree=train,
                states=cohort.states,
                encoded=encoded,
                params=params,
                fractions=list(cohort.budgets),
                cost_weight=cost_weight,
                seed=seed,
                fold=fold,
                device_name=device,
                deterministic=bool(repro["deterministic_torch"]),
                checkpoint_dir=output / "checkpoints" / f"seed_{seed}" / f"fold_{fold}",
                resume=resume,
                progress=True,
                experiment_id=experiment_id,
            )
            predictors[fold] = value_predictor(variant, checkpoint, params, encoded, cohort.states, device)
            references[fold] = checkpoint["reference_budget"]
            history.extend(checkpoint["history"])
        for fraction, cap in tqdm(cohort.budgets.items(), desc=f"Replay {seed}", unit="budget", leave=False):
            rows, trace = replay_values(
                variant=variant,
                seed=seed,
                fraction=fraction,
                cap=cap,
                hard_reserve=cohort.hard_reserve,
                tree=cohort.tree,
                folds=cohort.folds,
                predictors=predictors,
                references=references,
            )
            results.extend(_add_cost(row, cohort) for row in rows)
            traces.extend(trace)
    _write_csv(output / "task_results.csv", results)
    _write_csv(output / "decision_trace.csv", traces)
    _write_csv(output / "training_history.csv", history)
    _write_json(
        output / "manifest.json", {"experiment_id": experiment_id, "variant": variant, "rows": len(results)}
    )


def run(config_path: Path, *, mode: str, variant: str | None, device: str | None, resume: bool) -> Path:
    sources = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    protocol = yaml.safe_load(Path(sources["protocol_config"]).read_text(encoding="utf-8"))
    output = Path(sources["output_root"])
    baseline = Path(sources["policy_baseline_root"])
    if output.resolve().is_relative_to(baseline.resolve()):
        raise ValueError("Value Learning output must be outside the original policy results directory")
    cohort = _read_cohort(protocol, sources)
    cost_weight = float(sources["cost_weight"])
    if not np.isfinite(cost_weight) or cost_weight < 0:
        raise ValueError("Invalid fixed cost weight")
    digest = hashlib.sha256(
        json.dumps([LABEL_SCHEMA, sources, protocol, cohort.folds], sort_keys=True).encode()
    )
    digest.update(Path(sources["accounting_csv"]).read_bytes())
    experiment_id = digest.hexdigest()

    oracle_dir = output / "oracle"
    if mode == "oracle":
        results, feasibility = _offline_oracles(cohort)
        _write_csv(oracle_dir / "task_results.csv", results)
        _write_csv(oracle_dir / "feasibility.csv", feasibility)
        _write_json(oracle_dir / "manifest.json", {"experiment_id": experiment_id, "rows": len(results)})
        return oracle_dir / "feasibility.csv"
    if mode == "report":
        rows = list(_baseline_rows(cohort, baseline))
        components = [(output / "runs" / item, item) for item in VARIANTS] + [(oracle_dir, None)]
        for folder, name in components:
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            part = _csv(folder / "task_results.csv")
            if (
                manifest["experiment_id"] != experiment_id
                or len(part) != manifest["rows"]
                or manifest.get("variant") != name
            ):
                raise ValueError(f"Completed artifact does not match the configured experiment: {folder}")
            rows.extend(part)
        return write_comparison(
            output=output,
            rows=rows,
            keys=cohort.tree.task_keys,
            datasets=cohort.tree.datasets,
            seeds=cohort.seeds,
            budgets=cohort.budgets,
            oracle_feasibility=_csv(oracle_dir / "feasibility.csv"),
            repetitions=int(protocol["reproducibility"]["bootstrap_repetitions"]),
        )

    encoded, cache = _embedding_cache(cohort, protocol, baseline)
    if mode == "check":
        path = output / "preflight.json"
        _write_json(
            path,
            {
                "experiment_id": experiment_id,
                "tasks": len(cohort.tree.task_keys),
                "states": len(cohort.states),
                "trajectories": int(cohort.tree.outcomes.size),
                "folds": 5,
                "seeds": cohort.seeds,
                "budgets": cohort.budgets,
                "branch_consistency": True,
                "cache": cache,
            },
        )
        return path
    if mode == "smoke":
        train_indices = [i for i, key in enumerate(cohort.tree.task_keys) if cohort.folds[key] != 0][:2]
        held_indices = [i for i, key in enumerate(cohort.tree.task_keys) if cohort.folds[key] == 0][:2]
        train, held = cohort.tree.subset(train_indices), cohort.tree.subset(held_indices)
        params = {**protocol["model"], "epochs": 1}
        with tempfile.TemporaryDirectory(prefix="darc-value-smoke-") as work:
            for name in VARIANTS:
                checkpoint = fit_values(
                    variant=name,
                    train_tree=train,
                    states=cohort.states,
                    encoded=encoded,
                    params=params,
                    fractions=[0.0, 1.0],
                    cost_weight=cost_weight,
                    seed=cohort.seeds[0],
                    fold=0,
                    device_name="cpu",
                    deterministic=True,
                    checkpoint_dir=Path(work) / name,
                    resume=False,
                    progress=False,
                    experiment_id=experiment_id,
                )
                predictor = value_predictor(name, checkpoint, params, encoded, cohort.states, "cpu")
                results, _ = replay_values(
                    variant=name,
                    seed=cohort.seeds[0],
                    fraction=1.0,
                    cap=2 * cohort.hard_reserve,
                    hard_reserve=cohort.hard_reserve,
                    tree=held,
                    folds=cohort.folds,
                    predictors={0: predictor},
                    references={0: checkpoint["reference_budget"]},
                )
                if len(results) != len(held.task_keys):
                    raise AssertionError("Smoke replay omitted a held-out task")
        path = output / "smoke.json"
        _write_json(
            path,
            {
                "passed": True,
                "variants": list(VARIANTS),
                "train_tasks": 2,
                "heldout_tasks": 2,
                "device": "cpu",
                "embedding_dimension": encoded.task.shape[1],
            },
        )
        return path
    if mode != "train" or variant not in VARIANTS:
        raise ValueError("Training requires a valid --variant")
    run_dir = output / "runs" / variant
    _evaluate(
        cohort,
        protocol,
        encoded,
        variant=variant,
        output=run_dir,
        device=device or protocol["semantic_encoder"]["device"],
        resume=resume,
        experiment_id=experiment_id,
        cost_weight=cost_weight,
    )
    return run_dir / "manifest.json"
