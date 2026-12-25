#!/usr/bin/env python3
"""Run Qwen3.8 direct-solve baseline across 503 Level-2 train tasks."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from agent_verify.analysis.execution_repair_pilot import (
    DATASETS,
    RepairResponse,
    _evaluators,
    _load_private_cases,
    _task_public,
    _write_csv,
    assert_teacher_prompt_is_public,
    call_disposition,
    classify_response_failure,
    load_raw_frozen_task_rows,
    project_path,
)
from agent_verify.budget import BudgetManager
from agent_verify.cbv_bench.config import load_cbv_config
from agent_verify.evaluation.bigcodebench_runner import (
    BigCodeBenchEvaluatorError,
    BigCodeBenchRunner,
)
from agent_verify.evaluation.humaneval_runner import SandboxUnavailable
from agent_verify.llm import LLMClient
from agent_verify.logging import JsonlStore
from agent_verify.schemas import InvocationContext, Message, ModelConfig, PublicTask, utc_now


def _load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _stable_rank(seed: int, task_key: str) -> str:
    return hashlib.sha256(f"direct503:{seed}:{task_key}".encode("utf-8")).hexdigest()


def _select_tasks(config: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    data_cfg = config["data"]
    sel_cfg = config["selection"]
    seed = int(sel_cfg["seed"])
    total_tasks = int(sel_cfg["total_tasks"])

    outcome_path = project_path(root, Path(data_cfg["outcome_table"]))
    with outcome_path.open(encoding="utf-8", newline="") as handle:
        pool = {row["task_key"]: row for row in csv.DictReader(handle)}

    completed_keys: set[str] = set()
    for rel_dir in data_cfg["completed_run_dirs"]:
        ckpt_dir = project_path(root, Path(rel_dir)) / "task_checkpoints"
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Missing task_checkpoints directory: {ckpt_dir}")
        for cp in ckpt_dir.glob("*.json"):
            payload = json.loads(cp.read_text(encoding="utf-8"))
            if payload.get("status") == "completed":
                completed_keys.add(str(payload["task_key"]))

    if len(completed_keys) >= total_tasks:
        ordered_completed = sorted(completed_keys, key=lambda key: _stable_rank(seed, key))[:total_tasks]
        chosen = [(key, "completed_403") for key in ordered_completed]
    else:
        ext_path = project_path(root, Path(data_cfg["extension_manifest"]))
        ext_payload = json.loads(ext_path.read_text(encoding="utf-8"))
        ext_keys = [
            str(row["task_key"])
            for row in ext_payload.get("tasks", [])
            if str(row["task_key"]) not in completed_keys
        ]
        needed = total_tasks - len(completed_keys)
        if len(ext_keys) < needed:
            raise ValueError(
                f"Requested {total_tasks} tasks, but only {len(completed_keys)} completed "
                f"+ {len(ext_keys)} extension tasks available."
            )
        ordered_completed = sorted(completed_keys, key=lambda key: _stable_rank(seed, key))
        ordered_ext = sorted(ext_keys, key=lambda key: _stable_rank(seed, key))[:needed]
        chosen = [(key, "completed_403") for key in ordered_completed] + [
            (key, "full121_extension") for key in ordered_ext
        ]

    selected: list[dict[str, Any]] = []
    for rank, (key, source_group) in enumerate(chosen):
        row = pool[key]
        selected.append(
            {
                "rank": rank,
                "task_key": key,
                "dataset": row["dataset"],
                "task_id": row["task_id"],
                "cohort": row["cohort"],
                "solvability_category": row["solvability_category"],
                "source_group": source_group,
            }
        )
    return selected


def _write_or_verify_selection(path: Path, selected: list[dict[str, Any]], config: dict[str, Any]) -> None:
    payload = {
        "schema_version": "qwen38-direct-solve-selection-v1",
        "seed": int(config["selection"]["seed"]),
        "total_tasks": len(selected),
        "datasets": dict(Counter(row["dataset"] for row in selected)),
        "source_groups": dict(Counter(row["source_group"] for row in selected)),
        "tasks": selected,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("tasks") != payload["tasks"]:
            raise ValueError(f"Locked selection differs from regeneration: {path}")
        return
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _teacher_model(config: dict[str, Any], cbv: Any) -> ModelConfig:
    t = config["teacher"]
    return cbv.models.teacher.model_copy(
        update={
            "model_id": t["model_id"],
            "base_url": t["base_url"],
            "prompt_version": t["prompt_version"],
            "temperature": float(t["temperature"]),
            "top_p": float(t["top_p"]),
            "top_k": int(t["top_k"]),
            "max_output_tokens": int(t["max_output_tokens"]),
        }
    )


def _teacher_ready(model: ModelConfig, api_key_env: str) -> dict[str, Any]:
    import os
    import httpx

    base_url = model.base_url.rstrip("/")
    api_key = os.environ.get(api_key_env, "")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    response = httpx.get(base_url + "/models", headers=headers, timeout=5.0)
    response.raise_for_status()
    ids = [str(item.get("id")) for item in response.json().get("data", [])]
    return {
        "base_url": base_url,
        "expected_model": model.model_id,
        "models": ids,
        "ready": model.model_id in ids,
    }


def _direct_messages(task: PublicTask, dataset: str, system_prompt: str) -> list[Message]:
    user = "\n\n".join(
        [
            f"TASK_ID: {task.task_id}\nBENCHMARK: {dataset}\nENTRY_POINT: "
            f"{task.entry_point or 'stdin/stdout program'}",
            f"PUBLIC PROBLEM:\n{task.prompt}",
        ]
    )
    messages = [Message(role="system", content=system_prompt), Message(role="user", content=user)]
    assert_teacher_prompt_is_public(messages)
    return messages


def _request_overrides(teacher_cfg: dict[str, Any]) -> dict[str, Any]:
    overrides: dict[str, Any] = {"include_reasoning": bool(teacher_cfg.get("include_reasoning", True))}
    if teacher_cfg.get("thinking_token_budget") is not None:
        overrides["thinking_token_budget"] = int(teacher_cfg["thinking_token_budget"])
    return overrides


def _write_outputs(output_root: Path, selected: list[dict[str, Any]], results: list[dict[str, Any]], config: dict[str, Any]) -> None:
    table_root = output_root / "tables"
    _write_csv(table_root / "task_results.csv", results)

    summary_rows: list[dict[str, Any]] = []
    for dataset in (*DATASETS, "combined"):
        rows = results if dataset == "combined" else [r for r in results if r["dataset"] == dataset]
        if not rows:
            continue
        passed = sum(bool(r.get("passed")) for r in rows)
        summary_rows.append(
            {
                "dataset": dataset,
                "tasks": len(rows),
                "completed_calls": sum(r.get("teacher_status") == "completed" for r in rows),
                "failed_calls": sum(r.get("teacher_status") != "completed" for r in rows),
                "syntax_valid": sum(bool(r.get("syntax_validated")) for r in rows),
                "evaluated": sum("passed" in r and not r.get("evaluation_infrastructure_error") for r in rows),
                "infra_errors": sum(bool(r.get("evaluation_infrastructure_error")) for r in rows),
                "passed": passed,
                "accuracy": passed / len(rows),
                "input_tokens": sum(int(r.get("teacher_input_tokens", 0)) for r in rows),
                "output_tokens": sum(int(r.get("teacher_output_tokens", 0)) for r in rows),
                "total_tokens": sum(int(r.get("teacher_total_tokens", 0)) for r in rows),
                "reasoning_tokens": sum(int(r.get("reasoning_tokens", 0)) for r in rows),
                "teacher_latency_seconds": sum(float(r.get("teacher_latency_seconds", 0.0)) for r in rows),
                "evaluation_latency_seconds": sum(float(r.get("evaluation_latency_seconds", 0.0)) for r in rows),
            }
        )
    _write_csv(table_root / "dataset_summary.csv", summary_rows)

    combined = next(row for row in summary_rows if row["dataset"] == "combined")
    summary_payload = {
        "schema_version": "qwen38-direct-solve-summary-v1",
        "model_id": config["teacher"]["model_id"],
        "thinking_token_budget": config["teacher"]["thinking_token_budget"],
        "max_output_tokens": config["teacher"]["max_output_tokens"],
        "requested_tasks": len(selected),
        "results": len(results),
        "by_dataset": {row["dataset"]: row for row in summary_rows},
    }
    (output_root / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    report_dir = output_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "qwen38_direct_solve_503_report.md"
    lines = [
        "# Qwen3.8 Direct-Solve Standalone Baseline (503 Level-2 Train Tasks)",
        "",
        f"Model: `{config['teacher']['model_id']}` (1-shot direct solve, `thinking_token_budget={config['teacher']['thinking_token_budget']}`, `max_output_tokens={config['teacher']['max_output_tokens']}`).",
        "",
        f"**Headline:** {combined['passed']}/{combined['tasks']} passed ({100 * combined['accuracy']:.2f}%), total Teacher tokens: **{combined['total_tokens']:,}** (avg **{combined['total_tokens'] / combined['tasks']:,.0f}** tokens/task).",
        "",
        "| Dataset | Tasks | Completed | Passed | Accuracy | Total tokens | Reasoning tokens | Avg tokens/task |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['dataset']} | {row['tasks']} | {row['completed_calls']} | {row['passed']} | "
            f"{100 * row['accuracy']:.2f}% | {row['total_tokens']:,} | {row['reasoning_tokens']:,} | "
            f"{row['total_tokens'] / row['tasks']:,.0f} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": "qwen38-direct-solve-run-v1",
        "status": "complete" if len(results) == len(selected) else "incomplete",
        "tasks": len(selected),
        "completed_results": len(results),
        "passed": combined["passed"],
        "accuracy": combined["accuracy"],
        "total_tokens": combined["total_tokens"],
        "report": str(report_path),
    }
    (output_root / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def run_pilot(config: dict[str, Any], root: Path, *, mode: str, resume: bool) -> dict[str, Any]:
    rt = config["runtime"]
    output_root = project_path(root, Path(rt["output_root"]))
    selected = _select_tasks(config, root)
    selection_path = output_root / "selection" / "selected_tasks.json"
    _write_or_verify_selection(selection_path, selected, config)

    prompt_path = project_path(root, Path(config["teacher"]["system_prompt_path"]))
    system_prompt = prompt_path.read_text(encoding="utf-8").strip()
    if not system_prompt:
        raise ValueError(f"Empty system prompt: {prompt_path}")

    frozen_root = project_path(root, Path(config["data"]["frozen_root"]))
    raw_task_rows = load_raw_frozen_task_rows(frozen_root, config["data"]["split"])
    bcb_public = [_task_public(raw_task_rows[r["task_key"]]) for r in selected if r["dataset"] == "bigcodebench"]
    BigCodeBenchRunner.check_dependencies(bcb_public)

    plan = {
        "mode": mode,
        "tasks": len(selected),
        "datasets": dict(Counter(r["dataset"] for r in selected)),
        "source_groups": dict(Counter(r["source_group"] for r in selected)),
        "selection_manifest": str(selection_path),
        "output_root": str(output_root),
    }
    (output_root / "planning").mkdir(parents=True, exist_ok=True)
    (output_root / "planning" / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if mode == "dry-run":
        return plan

    active = selected[: int(config["smoke"]["total_tasks"])] if mode == "smoke" else selected
    run_root = output_root / "run"
    run_root.mkdir(parents=True, exist_ok=True)
    if not resume and any(
        (run_root / name).exists() for name in ("call_ledger.jsonl", "teacher_invocations.jsonl", "task_results.jsonl")
    ):
        raise FileExistsError(f"{run_root} already contains a run; pass --resume")

    cbv = load_cbv_config(project_path(root, Path(rt["cbv_config"])))
    cbv = cbv.model_copy(
        update={
            "evaluation": cbv.evaluation.model_copy(
                update={
                    "timeout_seconds": int(rt["evaluator_timeout_seconds"]),
                    "memory_mb": int(rt["evaluator_memory_mb"]),
                    "max_processes": int(rt["evaluator_max_processes"]),
                }
            )
        }
    )
    teacher_model = _teacher_model(config, cbv)
    ready = _teacher_ready(teacher_model, cbv.provider.api_key_env)
    if not ready["ready"]:
        raise RuntimeError(f"Teacher endpoint is not ready: {ready}")

    provider = cbv.provider.model_copy(
        update={
            "max_retries": 0,
            "timeout_seconds": float(config["teacher"]["timeout_seconds"]),
            "response_format": config["teacher"]["response_format"],
        }
    )
    invocation_store = JsonlStore(run_root / "teacher_invocations.jsonl")
    ledger_store = JsonlStore(run_root / "call_ledger.jsonl")
    result_store = JsonlStore(run_root / "task_results.jsonl")
    client = LLMClient(provider, BudgetManager(cbv.budget, provider), invocation_store)

    existing_teacher: dict[str, dict[str, Any]] = {}
    existing_evaluated: dict[str, dict[str, Any]] = {}
    for row in result_store.read_all():
        key = row["task_key"]
        if row.get("teacher_status") in {"completed", "failed", "ambiguous"}:
            existing_teacher[key] = row
        if "passed" in row and not row.get("evaluation_infrastructure_error"):
            existing_evaluated[key] = row

    progress = tqdm(
        active,
        desc="Qwen3.8 Direct-Solve",
        unit="task",
        disable=not bool(rt.get("progress", True)),
        dynamic_ncols=True,
    )
    for index, selection in enumerate(progress):
        key = selection["task_key"]
        if key in existing_teacher:
            continue

        ledger_rows = ledger_store.read_all()
        invocation_rows = invocation_store.read_all()
        disposition = call_disposition(key, ledger_rows, invocation_rows)
        call_id = f"{rt['run_id']}::{key}"

        if disposition == "ambiguous":
            row = {**selection, "teacher_status": "ambiguous", "failure_category": "ambiguous_interrupted_call"}
            result_store.append(row)
            existing_teacher[key] = row
            continue

        if disposition == "recover":
            invocation = [
                r for r in invocation_rows
                if r.get("context", {}).get("task_id") == key and r.get("context", {}).get("role") == "execution_repair"
            ][-1]
            solved = RepairResponse.model_validate(invocation["parsed_output"])
        elif disposition == "terminal_failed":
            invocation = [
                r for r in invocation_rows
                if r.get("context", {}).get("task_id") == key and r.get("context", {}).get("role") == "execution_repair"
            ][-1]
            meta = (invocation.get("attempts") or [{}])[-1].get("response_metadata") or {}
            row = {
                **selection,
                "teacher_status": "failed",
                "failure_category": "terminal_failed_prior_call",
                "teacher_input_tokens": int(invocation.get("input_tokens", 0)),
                "teacher_output_tokens": int(invocation.get("output_tokens", 0)),
                "teacher_total_tokens": int(invocation.get("input_tokens", 0)) + int(invocation.get("output_tokens", 0)),
                "teacher_latency_seconds": float(invocation.get("latency_seconds", 0.0)),
                "reasoning_tokens": int(meta.get("reasoning_tokens") or 0),
                "finish_reason": meta.get("finish_reason"),
            }
            result_store.append(row)
            existing_teacher[key] = row
            continue
        else:
            public_task = _task_public(raw_task_rows[key])
            messages = _direct_messages(public_task, selection["dataset"], system_prompt)
            ledger_store.append({"task_key": key, "call_id": call_id, "status": "call_started", "at": utc_now()})
            try:
                llm_result = client.invoke(
                    model=teacher_model,
                    messages=messages,
                    output_schema=RepairResponse,
                    context=InvocationContext(
                        task_id=key,
                        checkpoint=0,
                        role="execution_repair",
                        branch="direct_solve",
                        run_id=rt["run_id"],
                        seed=int(config["teacher"]["inference_seed"]) + index,
                    ),
                    mock_factory=lambda: RepairResponse(
                        strategy="complete_rewrite",
                        code_lines=["pass"],
                        explanation="Mock.",
                    ),
                    request_overrides=_request_overrides(config["teacher"]),
                )
                solved = RepairResponse.model_validate(llm_result.value.model_dump())
                ledger_store.append(
                    {
                        "task_key": key,
                        "call_id": call_id,
                        "status": "call_completed",
                        "invocation_id": llm_result.record.invocation_id,
                        "at": utc_now(),
                    }
                )
            except Exception as exc:
                inv = next(
                    (
                        item
                        for item in reversed(invocation_store.read_all())
                        if item.get("context", {}).get("task_id") == key
                        and item.get("context", {}).get("role") == "execution_repair"
                    ),
                    None,
                )
                failure_category = classify_response_failure(exc, inv)
                meta = ((inv or {}).get("attempts") or [{}])[-1].get("response_metadata") or {}
                ledger_store.append(
                    {
                        "task_key": key,
                        "call_id": call_id,
                        "status": "call_failed",
                        "failure_category": failure_category,
                        "error": f"{type(exc).__name__}: {exc}",
                        "at": utc_now(),
                    }
                )
                row = {
                    **selection,
                    "teacher_status": "failed",
                    "failure_category": failure_category,
                    "error": str(exc),
                    "teacher_input_tokens": int((inv or {}).get("input_tokens", 0)),
                    "teacher_output_tokens": int((inv or {}).get("output_tokens", 0)),
                    "teacher_total_tokens": int((inv or {}).get("input_tokens", 0)) + int((inv or {}).get("output_tokens", 0)),
                    "teacher_latency_seconds": float((inv or {}).get("latency_seconds", 0.0)),
                    "invocation_id": (inv or {}).get("invocation_id"),
                    "finish_reason": meta.get("finish_reason"),
                    "reasoning_tokens": int(meta.get("reasoning_tokens") or 0),
                }
                result_store.append(row)
                existing_teacher[key] = row
                continue

            invocation = [
                r for r in invocation_store.read_all()
                if r.get("context", {}).get("task_id") == key and r.get("context", {}).get("role") == "execution_repair"
            ][-1]

        meta = (invocation.get("attempts") or [{}])[-1].get("response_metadata") or {}
        row = {
            **selection,
            "teacher_status": "completed",
            "strategy": solved.strategy,
            "code": solved.repaired_code,
            "syntax_validated": True,
            "explanation": solved.explanation,
            "teacher_input_tokens": int(invocation.get("input_tokens", 0)),
            "teacher_output_tokens": int(invocation.get("output_tokens", 0)),
            "teacher_total_tokens": int(invocation.get("input_tokens", 0)) + int(invocation.get("output_tokens", 0)),
            "teacher_latency_seconds": float(invocation.get("latency_seconds", 0.0)),
            "invocation_id": invocation.get("invocation_id"),
            "finish_reason": meta.get("finish_reason"),
            "reasoning_tokens": int(meta.get("reasoning_tokens") or 0),
        }
        result_store.append(row)
        existing_teacher[key] = row
        progress.set_postfix(
            ok=sum(r.get("teacher_status") == "completed" for r in existing_teacher.values()),
            tokens=sum(int(r.get("teacher_total_tokens", 0)) for r in existing_teacher.values()),
        )

    # Strict barrier: evaluate hidden tests only after all Teacher calls finish.
    private_cases = _load_private_cases(root, cbv, active)
    evaluation_store = JsonlStore(run_root / "hidden_evaluations.jsonl")
    evaluators = _evaluators(root, cbv, evaluation_store)

    for selection in tqdm(active, desc="Hidden evaluation", unit="task", disable=not bool(rt.get("progress", True)), dynamic_ncols=True):
        key = selection["task_key"]
        if key in existing_evaluated:
            continue
        base = existing_teacher[key]
        if base.get("teacher_status") != "completed":
            eval_row = {**base, "passed": False, "evaluation_status": "TEACHER_FAILED"}
            result_store.append(eval_row)
            existing_evaluated[key] = eval_row
            continue
        ast.parse(str(base["code"]))
        evaluator = evaluators[selection["dataset"]]
        try:
            res = evaluator.evaluate(
                run_id=rt["run_id"],
                case=private_cases[key],
                code=str(base["code"]),
                branch="direct_solve",
            )
            eval_row = {
                **base,
                "passed": bool(res.passed),
                "evaluation_status": res.status,
                "evaluation_latency_seconds": res.latency_seconds,
            }
        except (BigCodeBenchEvaluatorError, SandboxUnavailable) as exc:
            eval_row = {
                **base,
                "passed": False,
                "evaluation_status": f"INFRASTRUCTURE_ERROR:{type(exc).__name__}",
                "evaluation_error": str(exc),
                "evaluation_infrastructure_error": True,
            }
        result_store.append(eval_row)
        existing_evaluated[key] = eval_row

    final_rows = [existing_evaluated[row["task_key"]] for row in active]
    if mode == "full":
        _write_outputs(output_root, selected, final_rows, config)
    return {
        "mode": mode,
        "tasks": len(final_rows),
        "passed": sum(bool(r.get("passed")) for r in final_rows),
        "total_tokens": sum(int(r.get("teacher_total_tokens", 0)) for r in final_rows),
        "output_root": str(output_root),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--check-teacher", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    config = _load_config(project_path(root, Path(args.config)))
    if args.check_teacher:
        cbv = load_cbv_config(project_path(root, Path(config["runtime"]["cbv_config"])))
        model = _teacher_model(config, cbv)
        out = _teacher_ready(model, cbv.provider.api_key_env)
    elif args.dry_run:
        out = run_pilot(config, root, mode="dry-run", resume=True)
    elif args.smoke:
        out = run_pilot(config, root, mode="smoke", resume=args.resume)
    else:
        out = run_pilot(config, root, mode="full", resume=args.resume)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
