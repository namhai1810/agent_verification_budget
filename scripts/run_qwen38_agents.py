#!/usr/bin/env python3
"""Run the fixed three-agent workflow with Qwen3.8 in every role."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from pyarrow.parquet import read_table
from run_qwen38_direct_solve import _teacher_ready
from tqdm import tqdm

from agent_verify.agents.fixed import CoderAgent, PlannerAgent, ReviewerAgent
from agent_verify.analysis.execution_repair_pilot import (
    _evaluators,
    _load_private_cases,
    _task_public,
    classify_response_failure,
    load_raw_frozen_task_rows,
)
from agent_verify.analysis.qwen38_vvv_pilot import _atomic_csv, _atomic_json, _reasoning_tokens
from agent_verify.budget import BudgetManager
from agent_verify.cbv_bench.config import load_cbv_config
from agent_verify.cbv_bench.tree import PrivacyGuard
from agent_verify.livecodebench_dataset import (
    DATASET_CONFIG,
    DATASET_ID,
    DATASET_REVISION,
    row_to_private_case,
)
from agent_verify.llm import LLMClient
from agent_verify.logging import JsonlStore, content_id
from agent_verify.schemas import CodeArtifact, InvocationContext, PlanArtifact, ReviewArtifact

ROLES = ("planner", "coder", "reviewer")
ARTIFACTS = (PlanArtifact, CodeArtifact, ReviewArtifact)


def select_tasks(cohort, count, seed):
    """Choose a fixed proportional subset using a hash of each task ID."""
    if not 1 <= count <= len(cohort):
        raise ValueError(f"Expected a task count from 1 to {len(cohort)}, got {count}")
    if count == len(cohort):
        return cohort
    groups = defaultdict(list)
    for row in cohort:
        groups[row["dataset"]].append(row)

    def rank(row):
        return hashlib.sha256(f"{seed}:{row['task_key']}".encode()).digest()

    quota = {dataset: divmod(len(rows) * count, len(cohort)) for dataset, rows in groups.items()}
    remaining = count - sum(size for size, _ in quota.values())
    priority = sorted(quota, key=lambda dataset: (-quota[dataset][1], dataset))
    extra = set(priority[:remaining])
    selected = [
        row
        for dataset, rows in groups.items()
        for row in sorted(rows, key=rank)[: quota[dataset][0] + (dataset in extra)]
    ]
    return sorted(selected, key=rank)


def evaluator_cases(root, cbv, selected):
    """Prefer the exact pinned LiveCodeBench snapshot already used by prior runs."""
    wanted = {row["task_id"]: row["task_key"] for row in selected if row["dataset"] == "livecodebench"}
    if not wanted:
        return _load_private_cases(root, cbv, selected)
    try:
        snapshot = hf_hub_download(
            repo_id=DATASET_ID,
            repo_type="dataset",
            revision=DATASET_REVISION,
            filename=f"{DATASET_CONFIG}/test-00000-of-00001.parquet",
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        return _load_private_cases(root, cbv, selected)
    live_cases = {
        wanted[task_id]: row_to_private_case(row)
        for row in read_table(snapshot).to_pylist()
        if (task_id := f"LiveCodeBench/{row['question_id']}") in wanted
    }
    if live_cases.keys() != set(wanted.values()):
        raise ValueError("Pinned LiveCodeBench snapshot is missing evaluator cases")
    others = _load_private_cases(root, cbv, [row for row in selected if row["dataset"] != "livecodebench"])
    return others | live_cases


class WorkflowInvocationLog(JsonlStore):
    """Index durable stage outcomes, allowing retries only for infrastructure failures."""

    def __init__(self, path):
        super().__init__(path)
        self.terminal = {}
        for row in self.read_all():
            self.index(row)

    def index(self, row):
        has_response = any(attempt.get("response_metadata") for attempt in row["attempts"])
        if row["parsed_output"] is not None or has_response:
            context = row["context"]
            self.terminal[context["task_id"], context["role"]] = row

    def append(self, value):
        row = value.model_dump(mode="json")
        super().append(row)
        self.index(row)


class WorkflowClient(LLMClient):
    def __init__(self, provider, budget, invocations, private_cases, thinking_cap):
        super().__init__(provider, budget, invocations)
        self.private_cases = private_cases
        self.thinking_cap = thinking_cap

    def invoke(self, *, messages, context, request_overrides=None, **kwargs):
        PrivacyGuard.assert_messages_public(messages, self.private_cases[context.task_id])
        return super().invoke(
            messages=messages,
            context=context,
            request_overrides={
                **(request_overrides or {}),
                "thinking_token_budget": self.thinking_cap,
                "include_reasoning": True,
            },
            **kwargs,
        )


def evaluate_task(task, selection, index, agents, invocations, evaluator, case, run_id, seed, on_stage):
    key = selection["task_key"]
    artifacts = []
    metrics = {}
    for checkpoint, (role, agent, schema) in enumerate(zip(ROLES, agents, ARTIFACTS, strict=True), start=1):
        on_stage(role)
        stage = (key, role)
        if stage not in invocations.terminal:
            context = InvocationContext(
                task_id=key,
                checkpoint=checkpoint,
                role=role,
                branch="qwen38_agents",
                run_id=run_id,
                seed=seed + 3 * index + checkpoint - 1,
            )
            try:
                agent.run(task, *artifacts, context)
            except ValueError:
                if stage not in invocations.terminal:
                    raise
        row = invocations.terminal[stage]
        metrics.update(
            {
                f"{role}_invocation_id": row["invocation_id"],
                f"{role}_tokens": row["input_tokens"] + row["output_tokens"],
                f"{role}_thinking_tokens": _reasoning_tokens(row),
                f"{role}_latency_seconds": row["latency_seconds"],
            }
        )
        if row["parsed_output"] is None:
            failure = classify_response_failure(ValueError(row.get("failure")), row)
            return {
                **selection,
                **metrics,
                "passed": False,
                "failed_stage": role,
                "evaluation_status": failure,
                "agent_calls": checkpoint,
            }
        artifacts.append(schema.model_validate(row["parsed_output"]))
    result = evaluator.evaluate(run_id=run_id, case=case, code=artifacts[-1].code, branch="qwen38_agents")
    return {
        **selection,
        **metrics,
        "passed": bool(result.passed),
        "failed_stage": "",
        "evaluation_status": result.status,
        "evaluation_latency_seconds": result.latency_seconds,
        "agent_calls": len(ROLES),
    }


def report(output, rows, model_settings):
    datasets = sorted({row["dataset"] for row in rows})
    summary = {}
    for dataset in ("combined", *datasets):
        chosen = [row for row in rows if dataset in ("combined", row["dataset"])]
        n = len(chosen)
        passed = sum(row["passed"] for row in chosen)
        summary[dataset] = {
            "tasks": n,
            "correct": passed,
            "accuracy": passed / n,
            "response_failures": sum(bool(row["failed_stage"]) for row in chosen),
            "agent_calls": sum(row["agent_calls"] for row in chosen),
            "total_tokens": sum(row["total_tokens"] for row in chosen),
            "thinking_tokens": sum(row["thinking_tokens"] for row in chosen),
            "mean_response_seconds": sum(row["response_seconds"] for row in chosen) / n,
        }
    _atomic_csv(output / "tables/task_results.csv", rows)
    _atomic_csv(
        output / "tables/dataset_summary.csv", [dict(dataset=key, **row) for key, row in summary.items()]
    )
    _atomic_json(output / "summary.json", {"model": model_settings, "datasets": summary})
    path = output / f"report/qwen38_agents_{len(rows)}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Qwen3.8 fixed Planner, Coder and Reviewer",
        "",
        f"Model `{model_settings['model_id']}` serves all three roles. Each reached role has one model call. "
        f"The evaluator scores the final Reviewer output on {len(rows)} tasks from the matched cohort.",
        "",
        "| Benchmark | Correct / tasks | Accuracy | Calls | Tokens | Thinking tokens | Mean response s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, row in summary.items():
        lines.append(
            f"| {dataset} | {row['correct']}/{row['tasks']} | {row['accuracy']:.2%} | "
            f"{row['agent_calls']:,} | "
            f"{row['total_tokens']:,} | {row['thinking_tokens']:,} | {row['mean_response_seconds']:.1f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    combined = summary["combined"]
    _atomic_json(
        output / "run_manifest.json",
        {
            "status": "complete",
            "completed_results": combined["tasks"],
            "report": str(path),
            **combined,
        },
    )
    return path


def run(root, config, *, dry_run, task_count=None, after_task_counts=()):
    settings = config["model"]
    runtime = config["runtime"]
    data = config["data"]
    output = root / runtime["output_root"]
    with (root / data["task_manifest"]).open(newline="", encoding="utf-8") as handle:
        cohort = list(csv.DictReader(handle))
    selected = [
        {"task_key": row["task_key"], "dataset": row["dataset"], "task_id": row["task_key"].split("::", 1)[1]}
        for row in cohort
    ]
    keys = {row["task_key"] for row in selected}
    if len(keys) != len(selected) or len(keys) != data["expected_tasks"]:
        raise ValueError("Invalid matched 500-task manifest")
    run_id = runtime["run_id"]
    if after_task_counts and task_count is None:
        raise ValueError("--after-task-count requires --task-count")
    excluded = set()
    after_suffix = ""
    for prior_count in after_task_counts:
        if not 1 <= prior_count < len(selected):
            raise ValueError("Each --after-task-count must name a prior task subset")
        previous = output.with_name(f"{output.name}_{prior_count}tasks{after_suffix}") / "selection/tasks.csv"
        with previous.open(newline="", encoding="utf-8") as handle:
            previous_ids = {row["task_key"] for row in csv.DictReader(handle)}
        if len(previous_ids) != prior_count or not previous_ids <= keys or previous_ids & excluded:
            raise ValueError(f"Prior task manifest does not match the expected subset: {previous}")
        excluded.update(previous_ids)
        after_suffix += f"_{prior_count}" if after_suffix else f"_after{prior_count}"
    if task_count is not None and (task_count != len(selected) or excluded):
        selected = [row for row in selected if row["task_key"] not in excluded]
        selected = select_tasks(selected, task_count, settings["inference_seed"])
        keys = {row["task_key"] for row in selected}
        suffix = f"_{task_count}tasks{after_suffix}"
        output = output.with_name(output.name + suffix)
        run_id += suffix
    raw = load_raw_frozen_task_rows(root / data["frozen_root"], "train")
    public = {key: _task_public(raw[key]) for key in keys}
    cbv = load_cbv_config(root / runtime["cbv_config"])
    cbv = cbv.model_copy(
        update={
            "evaluation": cbv.evaluation.model_copy(
                update={
                    "timeout_seconds": runtime["evaluator_timeout_seconds"],
                    "memory_mb": runtime["evaluator_memory_mb"],
                    "max_processes": runtime["evaluator_max_processes"],
                }
            )
        }
    )
    evaluators = _evaluators(root, cbv, JsonlStore(output / "run/evaluations.jsonl"))
    datasets = Counter(row["dataset"] for row in selected)
    for dataset in datasets:
        evaluator = evaluators[dataset]
        evaluator.check_sandbox()
        if hasattr(evaluator, "check_official_evaluator"):
            evaluator.check_official_evaluator()
        if hasattr(evaluator, "check_dependencies"):
            evaluator.check_dependencies(
                [public[row["task_key"]] for row in selected if row["dataset"] == dataset]
            )
    print(f"[preflight] Loading pinned evaluator cases for {len(selected)} tasks", flush=True)
    private_cases = evaluator_cases(root, cbv, selected)
    plan = {
        "tasks": len(selected),
        "datasets": dict(datasets),
        "max_agent_calls": len(selected) * len(ROLES),
        "roles": list(ROLES),
        "model": settings,
        "fingerprint": content_id("qwen38_agents", {"config": config, "selection": selected}),
    }
    if after_task_counts:
        plan["excluded_tasks"] = len(excluded)
    selection_path = output / "selection/plan.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != plan:
        raise ValueError("Experiment config or task cohort changed since initial setup")
    _atomic_json(selection_path, plan)
    _atomic_csv(selection_path.with_name("tasks.csv"), selected)
    if dry_run:
        return plan
    provider = cbv.provider.model_copy(
        update={"timeout_seconds": settings["timeout_seconds"], "max_retries": 0, "response_format": "none"}
    )
    models = [
        getattr(cbv.models, role).model_copy(
            update={
                key: settings[key]
                for key in ("model_id", "base_url", "temperature", "top_p", "top_k", "max_output_tokens")
            }
        )
        for role in ROLES
    ]
    readiness = _teacher_ready(models[0], cbv.provider.api_key_env)
    if not readiness["ready"]:
        raise RuntimeError(f"Qwen3.8 endpoint is not ready: {readiness}")
    invocations = WorkflowInvocationLog(output / "run/agent_invocations.jsonl")
    client = WorkflowClient(
        provider,
        BudgetManager(cbv.budget, provider),
        invocations,
        private_cases,
        settings["thinking_token_budget"],
    )
    agents = (
        PlannerAgent(client, models[0]),
        CoderAgent(client, models[1]),
        ReviewerAgent(client, models[2]),
    )
    results = JsonlStore(output / "run/task_results.jsonl")
    completed = {row["task_key"]: row for row in results.read_all()}
    pending = [(index, row) for index, row in enumerate(selected) if row["task_key"] not in completed]
    correct = sum(row["passed"] for row in completed.values())
    progress = tqdm(
        pending,
        total=len(selected),
        initial=len(completed),
        unit="task",
        dynamic_ncols=True,
        desc="Qwen3.8 agents",
    )
    for index, row in progress:
        key = row["task_key"]
        progress.set_postfix(task=key, passed=correct)
        result = evaluate_task(
            public[key],
            row,
            index,
            agents,
            invocations,
            evaluators[row["dataset"]],
            private_cases[key],
            run_id,
            settings["inference_seed"],
            lambda role, task_key=key, count=correct: progress.set_postfix(
                task=task_key, stage=role, passed=count
            ),
        )
        result.update(
            {
                name: sum(result.get(f"{role}_{field}", 0) for role in ROLES)
                for name, field in (
                    ("total_tokens", "tokens"),
                    ("thinking_tokens", "thinking_tokens"),
                    ("response_seconds", "latency_seconds"),
                )
            }
        )
        results.append(result)
        completed[key] = result
        correct += int(result["passed"])
        progress.set_postfix(task=key, passed=correct)
    return {"report": str(report(output, [completed[row["task_key"]] for row in selected], settings))}


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--task-count", type=int)
    parser.add_argument("--after-task-count", type=int, action="append", default=[])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    plan = run(
        root,
        config,
        dry_run=args.dry_run,
        task_count=args.task_count,
        after_task_counts=args.after_task_count,
    )
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
