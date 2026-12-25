"""Launch the 12 matched sampled-RL configurations and compare their offline replay."""

from __future__ import annotations

import hashlib
import json
import tempfile
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from agent_verify.analysis.darc_data import encode_or_load
from agent_verify.analysis.darc_fulltree_experiment import _reference_budget, _write_json
from agent_verify.analysis.darc_fulltree_experiment import run as run_fulltree
from agent_verify.analysis.darc_fulltree_model import FullTreePolicyCheckpoint
from agent_verify.analysis.darc_fulltree_rl_report import ALGORITHMS, PROFILES, write_rl_report
from agent_verify.analysis.darc_fulltree_rl_training import train_sampled_policy
from agent_verify.analysis.darc_fulltree_value import DIRECT
from agent_verify.analysis.darc_fulltree_value_experiment import _add_cost, _baseline_rows, _csv, _read_cohort
from agent_verify.analysis.darc_model import select_device


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _check_algorithms(settings: dict[str, Any]) -> None:
    if set(settings) != set(ALGORITHMS):
        raise ValueError("The comparison requires PPO, GRPO and A2C")
    for name, row in settings.items():
        group, updates = int(row["group_size"]), int(row["updates_per_rollout"])
        if group < 1 or updates < 1 or float(row["critic_weight"]) < 0:
            raise ValueError(f"Invalid rollout configuration for {name}")
        if name == "grpo" and (group < 2 or row["critic_weight"] != 0):
            raise ValueError("GRPO requires a same-task group and no critic")
        if name != "a2c" and not 0 < float(row["clip_ratio"]) < 1:
            raise ValueError(f"Invalid clipping parameter for {name}")
        if name == "a2c" and updates != 1:
            raise ValueError("A2C must update once per rollout")


def _check_folds(folder: Path, expected: dict[str, int]) -> None:
    rows = _csv(folder / "tables/task_folds.csv")
    if len(rows) != len(expected) or {row["task_key"]: int(row["fold"]) for row in rows} != expected:
        raise ValueError(f"Different held-out folds in {folder}")


def _report(config, protocols, cohort, output, workflow_id):
    qwen_root = Path(protocols["qwen3"]["output"]["root"])
    rows = []
    for row in _baseline_rows(cohort, qwen_root):
        if row["policy"] in ("Fixed CP3", DIRECT):
            rows.append(
                {
                    **row,
                    "encoder": "—",
                    "algorithm": "fixed" if row["policy"] == "Fixed CP3" else "direct",
                    "variant": "—",
                }
            )
        else:
            rows.append({**row, "encoder": "qwen3", "algorithm": "exact"})
    unixcoder_runs = [
        Path(protocols["unixcoder"]["output"]["root"]),
        Path(config["exact_unixcoder_no_anchor"]),
    ]
    for folder, variant in zip(unixcoder_runs, PROFILES, strict=True):
        _check_folds(folder, cohort.folds)
        for row in _csv(folder / "tables/deterministic_task_results.csv"):
            if row["variant"] == variant:
                rows.append({**_add_cost(row, cohort), "encoder": "unixcoder", "algorithm": "exact"})
    for enc in protocols:
        for algo in ALGORITHMS:
            folder = output / "runs" / enc / algo
            _assert_complete(folder, workflow_id)
            _check_folds(folder, cohort.folds)
            for row in _csv(folder / "tables/deterministic_task_results.csv"):
                if row["variant"] in PROFILES:
                    if cohort.folds[row["task_key"]] != int(row["fold"]):
                        raise ValueError(f"Incompatible held-out task in {folder}")
                    rows.append({**_add_cost(row, cohort), "encoder": enc, "algorithm": algo})
    return write_rl_report(
        output,
        rows,
        keys=cohort.tree.task_keys,
        datasets=cohort.tree.datasets,
        seeds=list(cohort.seeds),
        fractions=list(cohort.budgets),
        budgets=cohort.budgets,
        repetitions=int(protocols["qwen3"]["reproducibility"]["bootstrap_repetitions"]),
    )


def _assert_complete(folder: Path, workflow_id: str) -> None:
    manifest_path = folder / "rl_completed.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing completed PPO/GRPO/A2C experiment bundle: {folder}")
    receipt = json.loads(manifest_path.read_text(encoding="utf-8"))
    if receipt["workflow_id"] != workflow_id:
        raise ValueError(f"Run settings differ from the completed bundle: {folder}")
    for name in (
        "tables/deterministic_task_results.csv",
        "tables/task_folds.csv",
        "report/darc_fulltree_report.md",
    ):
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    if len(list((folder / "checkpoints/crossval").glob("*/seed_*/fold_*/model.pt"))) != 30:
        raise ValueError(f"Expected 30 saved fold models in {folder}")


def _smoke(config, protocols, cohort, encodings, output, workflow_id):
    tree = cohort.tree.subset(np.arange(2))
    with tempfile.TemporaryDirectory(prefix="darc-rl-smoke-") as directory:
        for enc, protocol in protocols.items():
            encoded = encodings[enc]
            for algo, settings in config["algorithms"].items():
                for variant in PROFILES:
                    folder = Path(directory) / enc / algo / variant
                    checkpoint = train_sampled_policy(
                        algorithm=algo,
                        settings=settings,
                        experiment_id=workflow_id,
                        all_states=cohort.states,
                        encoded=encoded,
                        train_tree=tree,
                        params={**protocol["model"], "epochs": 1},
                        optimization={**protocol["optimization"], "train_budget_fractions": [0.5]},
                        anchor={**protocol["anchor"], "pretrain_epochs": 1},
                        variant=variant,
                        reference_budget=_reference_budget(tree),
                        seed=cohort.seeds[0],
                        fold=0,
                        device_name="cpu",
                        deterministic=True,
                        checkpoint_path=folder / "model.pt",
                        last_path=folder / "last.pt",
                        resume=False,
                        progress={"tqdm": False},
                    )
                    FullTreePolicyCheckpoint.load(folder / "model.pt").instantiate("cpu")
                    assert checkpoint.history[-1]["episodes"] == 2 * settings["group_size"]
    path = output / "smoke.json"
    _write_json(path, {"completed": 12, "tasks_per_smoke": 2, "device": "cpu"})
    return path


def run_matrix(
    config_path: Path,
    *,
    mode: str,
    resume: bool,
    encoder: str | None = None,
    algorithm: str | None = None,
    device: str = "cuda",
) -> Path:
    config = _yaml(config_path)
    _check_algorithms(config["algorithms"])
    protocols = {name: _yaml(Path(path)) for name, path in config["encoders"].items()}
    qwen, unix = protocols["qwen3"], protocols["unixcoder"]
    for section in ("data", "reproducibility", "model", "optimization", "anchor", "evaluation"):
        first, second = qwen[section].copy(), unix[section].copy()
        if section == "data":
            first.pop("embedding_cache_split", None)
            second.pop("embedding_cache_split", None)
        if first != second:
            raise ValueError(f"Matched encoder configurations differ in {section}")
    roots = {name: Path(protocol["output"]["root"]) for name, protocol in protocols.items()}
    output = Path(config["output"])
    if any(output.resolve().is_relative_to(path.resolve()) for path in roots.values()):
        raise ValueError("Sampled-RL outputs must use a separate directory")
    cohort = _read_cohort(
        qwen, {**config, "policy_baseline_root": roots["qwen3"], "direct_solve_reference_tokens": 1_917_049}
    )
    for folder in (*roots.values(), Path(config["exact_unixcoder_no_anchor"])):
        _check_folds(folder, cohort.folds)
    digest = hashlib.sha256(
        json.dumps(["fulltree-sampled-rl-v1", config, protocols, cohort.folds], sort_keys=True).encode()
    )
    digest.update(Path(config["accounting_csv"]).read_bytes())
    workflow_id = digest.hexdigest()
    if mode == "report":
        return _report(config, protocols, cohort, output, workflow_id)

    encodings, signatures = {}, {}
    for enc, protocol in protocols.items():
        cache_root = roots[enc] / "embedding_cache"
        if not cache_root.is_dir():
            raise FileNotFoundError(cache_root)
        encoded, manifest = encode_or_load(
            [state.encoder_example for state in cohort.states],
            split=protocol["data"]["embedding_cache_split"],
            config=protocol["semantic_encoder"],
            cache_dir=cache_root,
            require_cache=True,
        )
        encodings[enc] = encoded
        signatures[enc] = manifest["encoder_signature"]
    if mode == "smoke":
        return _smoke(config, protocols, cohort, encodings, output, workflow_id)
    del encodings
    if mode == "check":
        path = output / "preflight.json"
        _write_json(
            path,
            {
                "workflow_id": workflow_id,
                "tasks": len(cohort.tree.task_keys),
                "settings": 12,
                "folds": 5,
                "seeds": cohort.seeds,
                "caps": cohort.budgets,
                "cached_encoders": signatures,
            },
        )
        return path

    select_device(device)
    jobs = [
        (enc, algo)
        for enc in protocols
        for algo in ALGORITHMS
        if (encoder is None or enc == encoder) and (algorithm is None or algorithm == algo)
    ]
    result = None
    for index, (enc, algo) in enumerate(jobs, 1):
        base = protocols[enc]
        folder = output / "runs" / enc / algo
        print(f"[{index}/{len(jobs)} bundles] {enc} · {algo.upper()} · CP3 anchor + no anchor", flush=True)
        receipt = folder / "rl_completed.json"
        if resume and receipt.is_file():
            _assert_complete(folder, workflow_id)
            result = folder / "report/darc_fulltree_report.md"
            print(f"Using completed bundle {folder}", flush=True)
            continue
        run_config = {
            **base,
            "output": {"root": str(folder)},
            "data": {**base["data"], "embedding_cache_dir": str(roots[enc] / "embedding_cache")},
            "semantic_encoder": {**base["semantic_encoder"], "device": device},
            "crossval": {"variants": list(PROFILES), "fold_local_reference_budget": True},
        }
        folder.mkdir(parents=True, exist_ok=True)
        settings = {
            "workflow_id": workflow_id,
            "encoder": enc,
            "algorithm": algo,
            "training": config["algorithms"][algo],
            "config": run_config,
        }
        spec = folder / "rl_settings.json"
        if spec.is_file() and json.loads(spec.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"Cannot mix checkpoints from different experiments in {folder}")
        _write_json(spec, settings)
        path = folder / "config.yaml"
        path.write_text(yaml.safe_dump(run_config), encoding="utf-8")
        result = run_fulltree(
            path,
            mode="crossval",
            resume=resume,
            require_cache=True,
            trainer=partial(
                train_sampled_policy,
                algorithm=algo,
                settings=config["algorithms"][algo],
                experiment_id=workflow_id,
            ),
        )
        _write_json(receipt, {"workflow_id": workflow_id, "report": str(result), "variants": list(PROFILES)})
    if mode == "all":
        return _report(config, protocols, cohort, output, workflow_id)
    if result is None:
        raise ValueError("No matching RL experiment bundle")
    return result
