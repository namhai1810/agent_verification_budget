from __future__ import annotations

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from agent_verify.analysis.darc_data import EncodedDARC
from agent_verify.analysis.darc_fulltree_data import PREFIX_INDEX, PREFIXES, SEQUENCES, FullTreeDataset
from agent_verify.analysis.darc_fulltree_value import (
    DIRECT,
    POLICY_BASELINES,
    TEACHER_ORACLE,
    TOTAL_ORACLE,
    VARIANTS,
    backward_induction,
    check_shared_prefixes,
    fit_values,
    replay_values,
    select_oracle_trajectories,
)
from agent_verify.analysis.darc_fulltree_value_report import write_comparison


def _spent(path: str, edges: np.ndarray) -> int:
    return sum(int(edges[PREFIX_INDEX[path[:i]]]) for i, action in enumerate(path) if action == "V")


def _tree(outcomes, edges=None) -> FullTreeDataset:
    outcomes = np.asarray(outcomes, dtype=np.float32).reshape(-1, 8)
    n = len(outcomes)
    if edges is None:
        edges = np.tile([4, 3, 2, 1, 5, 2, 4], (n, 1))
    return FullTreeDataset(
        tuple(f"task-{i}" for i in range(n)),
        ("benchmark",) * n,
        np.arange(n * 7).reshape(n, 7),
        outcomes,
        np.asarray([[_spent(path, edge) for path in SEQUENCES] for edge in edges]),
        np.asarray(edges),
        np.asarray([[_spent(path, edge) for path in PREFIXES] for edge in edges]),
    )


@pytest.mark.parametrize("budget", [0, 3, 5.5, 8, 16])
def test_backward_induction_matches_exhaustive_continuations(budget: float) -> None:
    tree = _tree(list(product((0, 1), repeat=8)))
    reference, weight = 16, 0.5
    allowances, q, feasible = backward_induction(tree, budget, reference, weight)
    for index, prefix in enumerate(PREFIXES):
        past = int(tree.prefix_spent[0, index])
        residual = max(0, budget - past)
        assert np.all(allowances[:, index] == residual)
        assert np.all(feasible[:, index] == (tree.edge_tokens[:, index] <= residual))
        for j, action in enumerate("SV"):
            continuations = [
                col
                for col, seq in enumerate(SEQUENCES)
                if seq.startswith(prefix + action) and tree.trajectory_tokens[0, col] - past <= residual
            ]
            if continuations:
                values = (
                    tree.outcomes[:, continuations]
                    - weight * (tree.trajectory_tokens[:, continuations] - past) / reference
                )
                np.testing.assert_allclose(q[:, index, j], values.max(axis=1))
            else:
                assert action == "V" and np.all(q[:, index, j] < -1 + 1e-6)


@pytest.mark.parametrize("basis", ["teacher", "total"])
def test_oracle_is_exact_and_reports_infeasible_funding(basis: str) -> None:
    tree = _tree([[0, 1, 0, 1, 0, 0, 1, 0], [1, 0, 1, 0, 0, 1, 1, 0], [0, 0, 0, 1, 1, 1, 1, 1]])
    costs = tree.trajectory_tokens.copy()
    if basis == "total":
        # A branch with a Teacher call can still be the cheapest overall due to Student costs.
        costs += np.asarray([[10, 1, 10, 8, 10, 14, 10, 10], [3] * 8, [7, 7, 8, 3, 2, 7, 8, 2]])
    idx = np.arange(len(costs))
    for cap in range(36):
        chosen, amount = select_oracle_trajectories(tree.outcomes, costs, cap)
        possible = [
            (int(tree.outcomes[idx, option].sum()), int(costs[idx, option].sum()))
            for option in product(range(8), repeat=len(costs))
            if costs[idx, option].sum() <= cap
        ]
        if not possible:
            assert chosen is None and amount == costs.min(axis=1).sum()
        else:
            optimum = min(possible, key=lambda score: (-score[0], score[1]))
            assert (tree.outcomes[idx, chosen].sum(), amount) == optimum


def test_preaction_artifacts_match_all_continuations_at_each_prefix() -> None:
    rows = {
        seq: {"artifact_snapshots": [{"observable": seq[:i]} for i in range(3)], "result": 0}
        for seq in SEQUENCES
    }
    group = {"task-0": SimpleNamespace(rows=rows)}
    rows["VVV"]["result"] = 1
    check_shared_prefixes(group)
    rows["VVV"]["artifact_snapshots"][1]["observable"] = "a future branch leaked into CP2"
    with pytest.raises(ValueError, match="Branch-inconsistent"):
        check_shared_prefixes(group)


def test_replay_debits_selected_edge_after_action_and_uses_realized_branch() -> None:
    tree = _tree([[0] * 8])
    calls = []

    def predict(state, budget):
        calls.append((state, budget))
        return 0.0, 1.0

    kwargs = dict(
        variant="fulltree_value",
        seed=42,
        fraction=1.0,
        cap=10,
        hard_reserve=5,
        folds={"task-0": 0},
        predictors={0: predict},
        references={0: 8},
    )
    rows, trace = replay_values(tree=tree, **kwargs)
    assert calls == [(PREFIX_INDEX[""], 8), (PREFIX_INDEX["V"], 4)]
    assert rows[0]["sequence"] == "VVS" and rows[0]["teacher_tokens"] == 6
    assert [row["remaining_global_before"] for row in trace] == [10, 6, 4]
    assert [row["actual_tokens_after_action"] for row in trace] == [4, 2, 0]
    # Change terminal outcomes and the cost of an unvisited alternative. Neither can affect policy calls.
    changed = _tree([[1] * 8], np.asarray([[4, 3, 2, 4, 5, 2, 4]]))
    changed_rows, changed_trace = replay_values(tree=changed, **kwargs)
    assert trace == changed_trace and changed_rows[0]["correct"] != rows[0]["correct"]


def test_selective_cp3_never_observes_a_non_ss_decision_and_respects_global_reserve() -> None:
    tree = _tree([[0] * 8])
    states = []

    def predict(state, budget):
        states.append((state, budget))
        return 0.2, 0.5

    common = dict(
        variant="selective_cp3",
        seed=42,
        fraction=1.0,
        hard_reserve=5,
        tree=tree,
        folds={"task-0": 0},
        predictors={0: predict},
        references={0: 1},
    )
    underfunded, _ = replay_values(cap=4, **common)
    assert not states and underfunded[0]["sequence"] == "SSS"
    funded, _ = replay_values(cap=5, **common)
    assert states == [(PREFIX_INDEX["SS"], 1)] and funded[0]["sequence"] == "SSV"


def test_training_is_invariant_to_heldout_labels_and_features(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    states = [SimpleNamespace(prefix=prefix) for prefix in PREFIXES * 2]
    outputs = []
    for value in (0, 1):
        # Same training task. Perturb every held-out terminal outcome and all of its embedding fields.
        tree = _tree([[0, 1] * 4, [value] * 8])
        emb = np.full((14, 8), 0.1, dtype=np.float32)
        emb[7:] += value * 100
        metadata = emb[:, :2].copy()
        encoded = EncodedDARC(
            tuple(str(i) for i in range(14)),
            emb,
            emb,
            emb,
            emb,
            emb[:, None, :],
            np.ones((14, 1), dtype=bool),
            metadata,
            np.asarray([len(p) for p in PREFIXES * 2]),
        )
        args = dict(
            variant="fulltree_value",
            train_tree=tree.subset([0]),
            states=states,
            encoded=encoded,
            params={
                "epochs": 1,
                "hidden_dim": 8,
                "attention_heads": 2,
                "dropout": 0.1,
                "task_batch_size": 1,
                "learning_rate": 0.01,
                "weight_decay": 0.0,
                "gradient_clip_norm": 5.0,
            },
            fractions=[0.0, 1.0],
            cost_weight=0.05,
            seed=42,
            fold=0,
            device_name="cpu",
            deterministic=True,
            checkpoint_dir=tmp_path / str(value),
            resume=False,
            progress=False,
            experiment_id="unit-test",
        )
        result = fit_values(**args)
        resume = fit_values(**{**args, "resume": True})
        assert result["history"] == resume["history"]
        outputs.append(resume)
    np.testing.assert_array_equal(outputs[0]["metadata_mean"], outputs[1]["metadata_mean"])
    for name in outputs[0]["state_dict"]:
        torch.testing.assert_close(
            outputs[0]["state_dict"][name], outputs[1]["state_dict"][name], rtol=0, atol=0
        )


def test_comparison_smoke_writes_two_cost_curves_and_budget_eligible_pairs(tmp_path) -> None:
    keys = ("a", "b")
    seeds = (1, 2, 3)
    budgets = {0.0: 0, 1.0: 10}
    rows, oracle_feasibility = [], []
    for fraction, cap in budgets.items():
        for basis, oracle in (("teacher", TEACHER_ORACLE), ("total", TOTAL_ORACLE)):
            feasible = basis == "teacher" or cap > 0
            oracle_feasibility.append(
                {
                    "budget_basis": basis,
                    "budget_fraction": str(fraction),
                    "policy": oracle,
                    "feasible": str(feasible),
                }
            )
            policies = [*VARIANTS.values(), *POLICY_BASELINES.values(), DIRECT] if basis == "teacher" else []
            if feasible:
                policies.append(oracle)
            for policy, seed, key in product(policies, seeds, keys):
                tokens = int(cap > 0 or policy == DIRECT)
                extras = (
                    {
                        "cp1_calls": 0,
                        "cp2_calls": 0,
                        "cp3_calls": tokens,
                        "helpful_calls": tokens,
                        "harmful_calls": 0,
                        "no_change_calls": 0,
                    }
                    if policy != DIRECT
                    else {}
                )
                student = int(policy != DIRECT)
                rows.append(
                    {
                        "policy": policy,
                        "budget_fraction": fraction,
                        "budget_basis": basis,
                        "budget_tokens": cap,
                        "seed": seed,
                        "task_key": key,
                        "correct": int(key == "a"),
                        "teacher_tokens": tokens,
                        "total_tokens": tokens + student,
                        "student_tokens": student,
                        "teacher_calls": tokens,
                        "sequence": "SSV" if tokens else "SSS",
                        **extras,
                    }
                )
    report = write_comparison(
        output=tmp_path,
        rows=rows,
        keys=keys,
        datasets=("x", "x"),
        seeds=seeds,
        budgets=budgets,
        oracle_feasibility=oracle_feasibility,
        repetitions=30,
    )
    assert "Full-Tree Value Learning" in report.read_text()
    assert (tmp_path / "figures/accuracy_teacher_tokens.pdf").is_file()
    assert (tmp_path / "figures/accuracy_total_tokens.pdf").is_file()
    pairs = (tmp_path / "tables/paired_intervals.csv").read_text().splitlines()[1:]
    assert all(DIRECT not in row for row in pairs if row.startswith("teacher,0.0,0,"))
