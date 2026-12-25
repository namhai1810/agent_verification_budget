from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from agent_verify.analysis.darc_data import EncodedDARC
from agent_verify.analysis.darc_fulltree_data import SEQUENCES, FullTreeDataset
from agent_verify.analysis.darc_paper_baselines_data import (
    PaperBaselineData,
    semantic_features,
    structured_features,
)
from agent_verify.analysis.darc_paper_baselines_experiment import (
    _replay_learned,
    _stable_order,
)
from agent_verify.analysis.darc_paper_baselines_models import ActionEstimate


class _AlwaysVerify:
    def predict(self, *args: object, **kwargs: object) -> list[ActionEstimate]:
        return [ActionEstimate(0.9, 0.01, 0.09, 5.0, 1.0, 0.1, 1.0)]


def _synthetic() -> PaperBaselineData:
    keys = ("humaneval::one", "humaneval::two")
    state_indices = np.arange(14, dtype=np.int64).reshape(2, 7)
    edge = np.full((2, 7), 5, dtype=np.float32)
    terminal = np.asarray(
        [[sum(action == "V" for action in sequence) * 5 for sequence in SEQUENCES]] * 2,
        dtype=np.float32,
    )
    outcomes = np.asarray([[0, 1, 0, 1, 1, 0, 1, 1]] * 2, dtype=np.float32)
    tree = FullTreeDataset(
        task_keys=keys,
        datasets=("humaneval", "humaneval"),
        state_indices=state_indices,
        outcomes=outcomes,
        trajectory_tokens=terminal,
        edge_tokens=edge,
        prefix_spent=np.zeros((2, 7), dtype=np.float32),
    )
    groups = {}
    for key in keys:
        rows = {
            sequence: {
                "teacher_input_tokens": int(terminal[0, index]),
                "teacher_output_tokens": 0,
                "teacher_reasoning_tokens": 0,
                "teacher_total_tokens": int(terminal[0, index]),
                "total_latency_seconds": 0.0,
            }
            for index, sequence in enumerate(SEQUENCES)
        }
        groups[key] = SimpleNamespace(rows=rows)
    dimension = 4
    encoded = EncodedDARC(
        state_keys=tuple(f"state-{index}" for index in range(14)),
        task=np.ones((14, dimension), dtype=np.float32),
        artifact=np.ones((14, dimension), dtype=np.float32) * 2,
        history=np.ones((14, dimension), dtype=np.float32) * 3,
        current_role=np.ones((14, dimension), dtype=np.float32) * 4,
        downstream=np.ones((14, 3, dimension), dtype=np.float32) * 5,
        downstream_mask=np.ones((14, 3), dtype=bool),
        metadata=np.ones((14, 6), dtype=np.float32),
        checkpoint=np.asarray([0, 1, 1, 2, 2, 2, 2] * 2),
    )
    prefixes = ("", "S", "V", "SS", "SV", "VS", "VV")
    states = [SimpleNamespace(prefix=prefix) for _key in keys for prefix in prefixes]
    return PaperBaselineData(
        groups=groups,
        metadata={key: {} for key in keys},
        states=states,
        tree=tree,
        encoded=encoded,
        folds={key: 0 for key in keys},
        effect_labels=np.zeros((2, 7), dtype=np.int8),
        direct_skip=np.zeros((2, 7), dtype=np.int8),
        direct_verify=np.ones((2, 7), dtype=np.int8),
        edge_input_tokens=edge,
        edge_output_tokens=np.zeros_like(edge),
        edge_reasoning_tokens=np.zeros_like(edge),
        edge_latency=np.zeros_like(edge),
    )


def test_config_locks_297_training_tasks_and_forbids_other_splits() -> None:
    config = yaml.safe_load(Path("configs/darc_qwen38_paper_baselines.yaml").read_text())
    assert config["data"]["expected_tasks"] == 297
    assert len(config["data"]["full8_roots"]) == 9
    assert config["reproducibility"]["folds"] == 5
    assert len(config["reproducibility"]["seeds"]) == 3
    assert config["evaluation"]["budget_fractions"] == [0.0, 0.25, 0.5, 0.75, 1.0]
    for field in ("frozen_test_access", "validation_access", "prospective_access"):
        assert config["evaluation"][field] == "forbidden"


def test_feature_views_are_observable_and_shape_stable() -> None:
    data = _synthetic()
    structured = structured_features(data)
    semantic = semantic_features(data)
    assert structured.shape == (14, 13)  # metadata + CP one-hot + history features
    assert semantic.shape == (14, 20)  # five frozen semantic views
    assert np.isfinite(structured).all() and np.isfinite(semantic).all()


def test_zero_budget_forces_skip_even_when_policy_requests_verify() -> None:
    data = _synthetic()
    results, traces = _replay_learned(
        variant="sevra_lr",
        seed=5,
        fraction=0.0,
        keys=list(data.tree.task_keys),
        data=data,
        structured=structured_features(data),
        semantic=semantic_features(data),
        models={0: _AlwaysVerify()},
        thresholds={0: {0.0: -100.0}},
        hard_reserve=10,
    )
    assert all(row["sequence"] == "SSS" for row in results)
    assert sum(row["teacher_calls"] for row in results) == 0
    assert all(row["action"] == "S" for row in traces)
    assert sum(row["actual_tokens_after_action"] for row in traces) == 0


def test_task_order_is_reproducible_and_seed_sensitive() -> None:
    keys = [f"task-{index}" for index in range(20)]
    assert _stable_order(keys, 7) == _stable_order(keys, 7)
    assert _stable_order(keys, 7) != _stable_order(keys, 8)


def test_entrypoint_exposes_required_modes_and_methods() -> None:
    shell = Path("scripts/run_darc_paper_baselines.sh").read_text()
    for value in (
        "--dry-run",
        "--smoke",
        "--crossval",
        "--resume",
        "sevra_lr",
        "latentgate",
        "evoroute_ts",
        "voi",
    ):
        assert value in shell
