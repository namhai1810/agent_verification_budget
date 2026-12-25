from __future__ import annotations

from itertools import product

import pytest

from agent_verify.analysis.darc_fulltree_rl_report import ALGORITHMS, PROFILES, write_rl_report

torch = pytest.importorskip("torch")

from agent_verify.analysis.darc_fulltree_rl_training import (  # noqa: E402
    clipped_loss,
    group_advantage,
    sample_paths,
)


def test_sampled_paths_use_only_matching_prefix_edges_and_charge_correct_costs() -> None:
    # This policy picks VSV: Root Verify, CP2 Skip after Verify, CP3 Verify after VS.
    logits = torch.tensor([[100.0, 0.0, -100.0, 0.0, 0.0, 100.0, 0.0]])
    outcomes = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    edges = torch.tensor([[4.0, 80.0, 30.0, 80.0, 80.0, 2.0, 80.0]])
    states, actions, returns, accuracy, cost = sample_paths(
        logits,
        outcomes,
        edges,
        group_size=3,
        token_price=0.1,
        generator=torch.Generator().manual_seed(1),
    )
    assert states.tolist() == [[[0, 2, 5]] * 3]
    assert actions.tolist() == [[[1, 0, 1]] * 3]
    assert accuracy.tolist() == [[1.0] * 3] and cost.tolist() == [[6.0] * 3]
    torch.testing.assert_close(returns, torch.tensor([[[0.4, 0.8, 0.8]] * 3]))


def test_group_centering_stays_local_to_task_and_handles_equal_rewards() -> None:
    rewards = torch.tensor([[0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]])
    result = group_advantage(rewards)
    torch.testing.assert_close(result, torch.tensor([[-1.0, -1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]))


def test_ppo_clips_in_the_pessimistic_direction_for_both_signs() -> None:
    ratio = torch.tensor([1.5, 0.5, 1.5, 0.5])
    advantage = torch.tensor([1.0, -1.0, -1.0, 1.0])
    result = clipped_loss(ratio.log(), torch.zeros_like(ratio), advantage, 0.2)
    assert result.item() == pytest.approx(-(1.2 - 0.8 - 1.5 + 0.5) / 4)


def test_comparison_collects_all_twelve_configurations(tmp_path) -> None:
    keys = ("a", "b")
    seeds = [5, 7, 11]
    fractions = [0.0, 1.0]
    budgets = {0.0: 0, 1.0: 12}
    policies = list(product(("qwen3", "unixcoder"), (*ALGORITHMS, "exact"), PROFILES))
    policies.extend([("—", "fixed", "—"), ("—", "direct", "—")])
    rows = []
    for (encoder, algo, variant), fraction, seed, key in product(policies, fractions, seeds, keys):
        teacher = 2 if fraction > 0 or algo == "direct" else 0
        student = int(algo != "direct")
        rows.append(
            {
                "encoder": encoder,
                "algorithm": algo,
                "variant": variant,
                "budget_fraction": fraction,
                "task_key": key,
                "seed": seed,
                "correct": int(key == "a" or algo == "ppo"),
                "teacher_tokens": teacher,
                "student_tokens": student,
                "total_tokens": teacher + student,
                "cp1_calls": 0,
                "cp2_calls": 0,
                "cp3_calls": int(teacher > 0),
                "helpful_calls": 0,
                "harmful_calls": 0,
                "no_change_calls": int(teacher > 0),
            }
        )
    path = write_rl_report(
        tmp_path,
        rows,
        keys=keys,
        datasets=("x", "y"),
        seeds=seeds,
        fractions=fractions,
        budgets=budgets,
        repetitions=20,
    )
    assert path.read_text().count("| PPO |") == 4
    assert (tmp_path / "figures/accuracy_teacher_tokens.jpg").exists()
    assert len((tmp_path / "tables/paired_accuracy.csv").read_text().splitlines()) == 49
