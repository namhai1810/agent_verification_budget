"""Leakage-safe data contract for paper-adapted verification baselines."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from agent_verify.analysis.cbv_v01_experiment import _passed
from agent_verify.analysis.darc_data import EncodedDARC, encode_or_load
from agent_verify.analysis.darc_fulltree_data import (
    PREFIXES,
    FullTreeDataset,
    assert_disjoint_folds,
    build_fulltree_dataset,
)
from agent_verify.analysis.darc_qwen38_data import (
    assign_stratified_task_folds,
    load_qwen38_full8_groups,
)
from agent_verify.analysis.darc_v04_data import build_states


@dataclass(frozen=True)
class PaperBaselineData:
    groups: dict[str, Any]
    metadata: dict[str, dict[str, Any]]
    states: list[Any]
    tree: FullTreeDataset
    encoded: EncodedDARC | None
    folds: dict[str, int]
    effect_labels: np.ndarray  # [tasks, 7], -1/0/+1
    direct_skip: np.ndarray  # [tasks, 7]
    direct_verify: np.ndarray  # [tasks, 7]
    edge_input_tokens: np.ndarray
    edge_output_tokens: np.ndarray
    edge_reasoning_tokens: np.ndarray
    edge_latency: np.ndarray


def direct_sequence(prefix: str, action: str) -> str:
    return prefix + action + "S" * (2 - len(prefix))


def _component_edge(group: Any, prefix: str, field: str) -> float:
    before = group.rows[prefix + "S" * (3 - len(prefix))]
    after = group.rows[direct_sequence(prefix, "V")]
    return max(0.0, float(after.get(field, 0) or 0) - float(before.get(field, 0) or 0))


def _targets(groups: dict[str, Any], keys: tuple[str, ...]) -> tuple[np.ndarray, ...]:
    skip_rows: list[list[int]] = []
    verify_rows: list[list[int]] = []
    input_rows: list[list[float]] = []
    output_rows: list[list[float]] = []
    reasoning_rows: list[list[float]] = []
    latency_rows: list[list[float]] = []
    for key in keys:
        group = groups[key]
        skip_rows.append([_passed(group.rows[direct_sequence(prefix, "S")]) for prefix in PREFIXES])
        verify_rows.append([_passed(group.rows[direct_sequence(prefix, "V")]) for prefix in PREFIXES])
        input_rows.append([_component_edge(group, prefix, "teacher_input_tokens") for prefix in PREFIXES])
        output_rows.append([_component_edge(group, prefix, "teacher_output_tokens") for prefix in PREFIXES])
        reasoning_rows.append(
            [_component_edge(group, prefix, "teacher_reasoning_tokens") for prefix in PREFIXES]
        )
        latency_rows.append([_component_edge(group, prefix, "total_latency_seconds") for prefix in PREFIXES])
    skip = np.asarray(skip_rows, dtype=np.int8)
    verify = np.asarray(verify_rows, dtype=np.int8)
    return (
        skip,
        verify,
        verify - skip,
        np.asarray(input_rows, dtype=np.float32),
        np.asarray(output_rows, dtype=np.float32),
        np.asarray(reasoning_rows, dtype=np.float32),
        np.asarray(latency_rows, dtype=np.float32),
    )


def load_paper_baseline_data(
    config: dict[str, Any], *, output: Path, with_embeddings: bool
) -> tuple[PaperBaselineData, dict[str, Any]]:
    data_cfg = config["data"]
    expected_tasks = int(data_cfg["expected_tasks"])
    matched_rows: dict[str, dict[str, str]] = {}
    if data_cfg.get("matched_task_manifest"):
        with Path(data_cfg["matched_task_manifest"]).open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        matched_rows = {row["task_key"]: row for row in rows}
        if len(matched_rows) != len(rows) or len(rows) != expected_tasks:
            raise ValueError("Wrong task count or duplicate task ID in the matched manifest")
    groups, metadata = load_qwen38_full8_groups(
        [Path(value) for value in data_cfg["full8_roots"]],
        frozen_root=Path(data_cfg["frozen_root"]),
        expected_tasks=expected_tasks,
        catalog_splits=("train",),
        task_keys=set(matched_rows) if matched_rows else None,
    )
    for key, row in matched_rows.items():
        source = metadata[key]
        if source["dataset"] != row["dataset"] or Path(source["checkpoint_path"]).resolve() != Path(
            row["full8_source"]
        ).resolve():
            raise ValueError(f"Checkpoint differs from matched benchmark source for {key}")
    states, lookup = build_states(groups)
    tree = build_fulltree_dataset(groups, states, lookup)
    folds = assign_stratified_task_folds(
        metadata,
        folds=int(config["reproducibility"]["folds"]),
        seed=int(config["reproducibility"]["fold_seed"]),
    )
    assert_disjoint_folds(tree.task_keys, folds, int(config["reproducibility"]["folds"]))
    targets = _targets(groups, tree.task_keys)
    encoded = None
    cache_manifest: dict[str, Any] = {"loaded": False}
    if with_embeddings:
        cache_split = str(data_cfg.get("embedding_cache_split", "darc_qwen38_paper_baselines_297"))
        cache_dir = Path(data_cfg["embedding_cache_dir"]) if data_cfg.get("embedding_cache_dir") else (output / "embedding_cache")
        encoded, cache_manifest = encode_or_load(
            [state.encoder_example for state in states],
            split=cache_split,
            config=config["semantic_encoder"],
            cache_dir=cache_dir,
        )
    data = PaperBaselineData(
        groups=groups,
        metadata=metadata,
        states=states,
        tree=tree,
        encoded=encoded,
        folds=folds,
        direct_skip=targets[0],
        direct_verify=targets[1],
        effect_labels=targets[2],
        edge_input_tokens=targets[3],
        edge_output_tokens=targets[4],
        edge_reasoning_tokens=targets[5],
        edge_latency=targets[6],
    )
    return data, cache_manifest


def state_rows(data: PaperBaselineData, task_rows: np.ndarray) -> np.ndarray:
    return data.tree.state_indices[np.asarray(task_rows, dtype=np.int64)].reshape(-1)


def structured_features(data: PaperBaselineData) -> np.ndarray:
    if data.encoded is None:
        raise RuntimeError("Embeddings/features were not loaded")
    history = np.zeros((len(data.states), 4), dtype=np.float32)
    for index, state in enumerate(data.states):
        prefix = state.prefix
        history[index] = (
            float(len(prefix)),
            float(prefix.count("V")),
            float(prefix[:1] == "V"),
            float(prefix[-1:] == "V"),
        )
    checkpoint = np.eye(3, dtype=np.float32)[data.encoded.checkpoint]
    return np.column_stack((data.encoded.metadata, checkpoint, history)).astype(np.float32)


def semantic_features(data: PaperBaselineData) -> np.ndarray:
    if data.encoded is None:
        raise RuntimeError("Embeddings were not loaded")
    mask = data.encoded.downstream_mask[..., None]
    denominator = np.maximum(mask.sum(axis=1), 1)
    downstream = (data.encoded.downstream * mask).sum(axis=1) / denominator
    return np.column_stack(
        (
            data.encoded.task,
            data.encoded.artifact,
            data.encoded.history,
            data.encoded.current_role,
            downstream,
        )
    ).astype(np.float32)


def audit_data(data: PaperBaselineData, hard_reserve: int) -> dict[str, Any]:
    tree = data.tree
    maximum = int(tree.edge_tokens.max())
    if maximum > hard_reserve:
        raise ValueError(f"Hard reserve {hard_reserve} is smaller than an observed edge ({maximum})")
    if len(tree.task_keys) * 8 != int(tree.outcomes.size):
        raise AssertionError("Full-8 completeness failed")
    if set(data.folds) != set(tree.task_keys):
        raise AssertionError("Fold map does not exactly cover the benchmark")
    return {
        "tasks": len(tree.task_keys),
        "trajectories": int(tree.outcomes.size),
        "observable_states": int(tree.state_indices.size),
        "datasets": {
            name: int(sum(value == name for value in tree.datasets)) for name in sorted(set(tree.datasets))
        },
        "fold_sizes": {
            str(fold): int(sum(data.folds[key] == fold for key in tree.task_keys))
            for fold in sorted(set(data.folds.values()))
        },
        "maximum_actual_edge_tokens_protocol_audit_only": maximum,
        "hard_call_token_reserve": hard_reserve,
        "duplicate_tasks": 0,
        "incomplete_tasks": 0,
        "catalog_splits_loaded": ["train"],
        "validation_accessed": False,
        "frozen_test_accessed": False,
        "prospective_accessed": False,
    }
