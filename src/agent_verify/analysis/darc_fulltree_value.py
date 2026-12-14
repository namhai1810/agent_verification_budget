"""Backward-induction targets, fold-local value training, and strict offline replay."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from tqdm.auto import tqdm

from agent_verify.analysis.cbv_v01_experiment import _artifact
from agent_verify.analysis.darc_data import EncodedDARC
from agent_verify.analysis.darc_fulltree_data import PREFIX_INDEX, PREFIXES, SEQUENCES, FullTreeDataset
from agent_verify.analysis.darc_fulltree_experiment import _reference_budget, _stable_order, _task_result
from agent_verify.analysis.darc_fulltree_model import base_arrays, network_class, policy_batch
from agent_verify.analysis.darc_fulltree_training import _atomic_torch_save, _metadata_statistics
from agent_verify.analysis.darc_model import _torch, select_device, set_determinism
from agent_verify.analysis.darc_v04_data import MultiHistoryState

VARIANTS = {
    "selective_cp3": "Selective CP3 Value Learning",
    "fulltree_value": "Full-Tree Value Learning · attention",
    "fulltree_value_no_attention": "Full-Tree Value Learning · mean pooling",
}
LABEL_SCHEMA = "darc-fulltree-value-v1"
TEACHER_ORACLE = "Offline Oracle · Teacher cap"
TOTAL_ORACLE = "Offline Oracle · total cap"
DIRECT = "Qwen3.8 Direct Solve"
POLICY_BASELINES = {
    "DARC Full-Tree · CP3 anchor": "Qwen3 CP3 Anchor",
    "DARC Full-Tree · no anchor": "Qwen3 No Anchor",
    "Always CP3": "Fixed CP3",
}
Predict = Callable[[int, float], tuple[float, float]]


def check_shared_prefixes(groups: dict[str, Any]) -> None:
    """Every continuation must expose the same pre-action artifact at a shared prefix."""
    for key, group in groups.items():
        for prefix in PREFIXES:
            matching = [group.rows[sequence] for sequence in SEQUENCES if sequence.startswith(prefix)]
            checkpoint = len(prefix) + 1
            reference = _artifact(matching[0], checkpoint)
            if any(_artifact(row, checkpoint) != reference for row in matching[1:]):
                raise ValueError(f"Branch-inconsistent input at {key} / {prefix or 'START'}")


def backward_induction(
    tree: FullTreeDataset, initial_allowance: float, reference_budget: float, cost_weight: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return allowances, finite Q targets [task, prefix, S/V], and Verify feasibility.

    Cost and reward are undiscounted. The score for infeasible Verify is a regression
    label only. It is excluded from every Bellman maximum, including its ancestors.
    """
    if initial_allowance < 0 or reference_budget <= 0 or cost_weight < 0:
        raise ValueError("Allowances and cost weight must be nonnegative and reference budget positive")
    residual = np.maximum(initial_allowance - tree.prefix_spent.astype(np.float64), 0.0)
    feasible = tree.edge_tokens <= residual
    unit_cost = cost_weight / reference_budget
    targets = np.empty((*residual.shape, 2), dtype=np.float32)
    best = np.empty(residual.shape, dtype=np.float32)
    invalid_verify = -1.0 - cost_weight * initial_allowance / reference_budget
    for prefix in reversed(PREFIXES):
        index = PREFIX_INDEX[prefix]
        for action_index, action in enumerate("SV"):
            child = prefix + action
            continuation = (
                tree.outcomes[:, SEQUENCES.index(child)] if len(child) == 3 else best[:, PREFIX_INDEX[child]]
            )
            if action == "V":
                continuation = np.where(
                    feasible[:, index], continuation - unit_cost * tree.edge_tokens[:, index], invalid_verify
                )
            targets[:, index, action_index] = continuation
        best[:, index] = np.maximum(targets[:, index, 0], targets[:, index, 1])
    return residual.astype(np.float32), targets, feasible


def select_oracle_trajectories(
    outcomes: np.ndarray, costs: np.ndarray, cap: int
) -> tuple[np.ndarray | None, int]:
    """Exact one-trajectory-per-task optimizer for binary rewards and a single cost cap."""
    if outcomes.ndim != 2 or outcomes.shape != costs.shape or outcomes.shape[1] != len(SEQUENCES):
        raise ValueError("Oracle inputs must be aligned Full-8 matrices")
    if (costs < 0).any() or not np.isin(outcomes, [0, 1]).all():
        raise ValueError("Oracle requires nonnegative costs and binary correctness")
    calls = np.asarray([sequence.count("V") for sequence in SEQUENCES])
    # Cheapest possible complete cohort; on cost ties choose correctness, then fewer Verify calls.
    chosen = np.lexsort((np.broadcast_to(calls, costs.shape), -outcomes.astype(np.int8), costs), axis=1)[:, 0]
    row_ids = np.arange(len(chosen))
    minimum = int(costs[row_ids, chosen].sum())
    if minimum > cap:
        return None, minimum
    spent = minimum
    upgrades = []
    for row, baseline in enumerate(chosen):
        if outcomes[row, baseline] == 1:
            continue
        successful = np.flatnonzero(outcomes[row] == 1)
        if len(successful):
            best = min(successful, key=lambda col: (costs[row, col], calls[col], col))
            upgrades.append((int(costs[row, best] - costs[row, baseline]), row, best))
    # Each upgrade buys exactly one correct task, so the cheapest k upgrades are optimal.
    for additional, row, best in sorted(upgrades):
        if spent + additional > cap:
            break
        chosen[row] = best
        spent += additional
    return chosen, spent


def _network(variant: str, embedding_dim: int, metadata_dim: int, params: dict[str, Any]) -> Any:
    return network_class()(
        embedding_dim,
        metadata_dim,
        params,
        output_dim=2,
        use_downstream_attention=variant != "fulltree_value_no_attention",
    )


def fit_values(
    *,
    variant: str,
    train_tree: FullTreeDataset,
    states: list[MultiHistoryState],
    encoded: EncodedDARC,
    params: dict[str, Any],
    fractions: list[float],
    cost_weight: float,
    seed: int,
    fold: int,
    device_name: str,
    deterministic: bool,
    checkpoint_dir: Path,
    resume: bool,
    progress: bool,
    experiment_id: str,
) -> dict[str, Any]:
    """Fit a fixed schedule using only labels and metadata statistics of training tasks."""
    torch = _torch()
    torch_seed = seed + 10_007 * (fold + 1)
    set_determinism(torch_seed, deterministic)
    device = select_device(device_name)
    columns = [PREFIX_INDEX["SS"]] if variant == "selective_cp3" else list(range(len(PREFIXES)))
    embedding_dim = encoded.task.shape[1]
    metadata_dim = encoded.metadata.shape[1]
    if variant == "selective_cp3":
        # Standardize only the states that can be both trained on and evaluated in this baseline.
        observed = encoded.metadata[train_tree.state_indices[:, columns].reshape(-1)]
        mean = observed.mean(axis=0).astype(np.float32)
        scale = observed.std(axis=0).astype(np.float32)
        scale[scale < 1e-6] = 1.0
    else:
        mean, scale = _metadata_statistics(encoded, train_tree)
    reference = _reference_budget(train_tree)
    digest = hashlib.sha256(json.dumps(train_tree.task_keys).encode())
    for array in (train_tree.outcomes, train_tree.edge_tokens, train_tree.prefix_spent):
        digest.update(array.tobytes())
    identity = (LABEL_SCHEMA, variant, seed, fold, experiment_id, digest.hexdigest())
    final_path = checkpoint_dir / "model.pt"
    last_path = checkpoint_dir / "last.pt"
    saved = None
    if final_path.exists() or last_path.exists():
        if not resume:
            raise FileExistsError(f"{checkpoint_dir} already contains a run; use --resume")
        saved = torch.load(
            final_path if final_path.exists() else last_path, map_location="cpu", weights_only=False
        )
        if saved["identity"] != identity:
            raise ValueError(f"Checkpoint feature, data, or protocol mismatch: {checkpoint_dir}")
        if final_path.exists():
            return saved

    inputs = base_arrays(encoded, states, mean, scale)
    network = _network(variant, embedding_dim, metadata_dim, params).to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=float(params["learning_rate"]), weight_decay=float(params["weight_decay"])
    )
    history = []
    if saved is not None:
        network.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        history = saved["history"]
    examples = [
        backward_induction(train_tree, fraction * reference, reference, cost_weight) for fraction in fractions
    ]
    state_indices = np.tile(train_tree.state_indices[:, columns].reshape(-1), len(fractions))
    allowance = np.concatenate([remaining[:, columns].reshape(-1) for remaining, _, _ in examples])
    targets = np.concatenate([q[:, columns].reshape(-1, 2) for _, q, _ in examples])
    batch_size = int(params["task_batch_size"]) * len(columns)
    epochs = range(len(history), int(params["epochs"]))
    bar = tqdm(epochs, desc=f"{variant} {seed} fold {fold}", unit="epoch", disable=not progress)
    for epoch in bar:
        epoch_seed = torch_seed + epoch
        torch.manual_seed(epoch_seed)
        permutation = np.random.default_rng(epoch_seed).permutation(len(state_indices))
        loss_sum = 0.0
        for start in range(0, len(permutation), batch_size):
            rows = permutation[start : start + batch_size]
            batch = policy_batch(
                inputs, state_indices[rows], allowance[rows], reference_budget=reference, device=device
            )
            expected = torch.as_tensor(targets[rows], device=device)
            loss = torch.nn.functional.mse_loss(network(batch), expected)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), float(params["gradient_clip_norm"]))
            optimizer.step()
            loss_sum += float(loss.detach()) * len(rows)
        history.append(
            {
                "variant": variant,
                "seed": seed,
                "fold": fold,
                "epoch": epoch + 1,
                "train_mse": loss_sum / len(permutation),
            }
        )
        bar.set_postfix(mse=f"{history[-1]['train_mse']:.4f}")
        _atomic_torch_save(
            {
                "identity": identity,
                "state_dict": network.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
            },
            last_path,
        )
    final = {
        "identity": identity,
        "state_dict": network.state_dict(),
        "history": history,
        "metadata_mean": mean,
        "metadata_scale": scale,
        "reference_budget": reference,
    }
    _atomic_torch_save(final, final_path)
    return final


def value_predictor(
    variant: str,
    checkpoint: dict[str, Any],
    params: dict[str, Any],
    encoded: EncodedDARC,
    states: list[MultiHistoryState],
    device_name: str,
) -> Predict:
    torch = _torch()
    device = select_device(device_name)
    model = _network(variant, encoded.task.shape[1], encoded.metadata.shape[1], params).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    inputs = base_arrays(encoded, states, checkpoint["metadata_mean"], checkpoint["metadata_scale"])

    def predict(state: int, allowance: float) -> tuple[float, float]:
        batch = policy_batch(
            inputs,
            np.asarray([state]),
            np.asarray([allowance]),
            reference_budget=checkpoint["reference_budget"],
            device=device,
        )
        with torch.inference_mode():
            skip, verify = model(batch)[0].tolist()
        return float(skip), float(verify)

    return predict


def replay_values(
    *,
    variant: str,
    seed: int,
    fraction: float,
    cap: int,
    hard_reserve: int,
    tree: FullTreeDataset,
    folds: dict[str, int],
    predictors: dict[int, Predict],
    references: dict[int, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    remaining = cap
    row_index = {key: row for row, key in enumerate(tree.task_keys)}
    results, traces = [], []
    order = _stable_order(tree.task_keys, seed)
    for position, key in enumerate(order):
        row = row_index[key]
        fold = folds[key]
        prefix = ""
        initial = min(remaining / (len(order) - position), references[fold])
        completed_cost = 0
        while len(prefix) < 3:
            before = remaining
            column = PREFIX_INDEX[prefix]
            allowance = max(initial - completed_cost, 0.0)
            q_skip = q_verify = None
            action = "S"
            if (variant != "selective_cp3" or prefix == "SS") and allowance > 0 and before >= hard_reserve:
                q_skip, q_verify = predictors[fold](int(tree.state_indices[row, column]), allowance)
                if not np.isfinite([q_skip, q_verify]).all():
                    raise ValueError("Nonfinite action values during replay")
                if q_verify > q_skip:
                    action = "V"
            cost = 0
            if action == "V":
                cost = int(tree.edge_tokens[row, column])
                if not 0 <= cost <= min(before, hard_reserve):
                    raise AssertionError("Recorded verification exceeds the reserved global ledger amount")
                completed_cost += cost
                remaining -= cost
            traces.append(
                {
                    "policy": VARIANTS[variant],
                    "seed": seed,
                    "budget_fraction": fraction,
                    "task_key": key,
                    "fold": fold,
                    "checkpoint": len(prefix) + 1,
                    "prefix": prefix or "START",
                    "observable_allowance": allowance,
                    "remaining_global_before": before,
                    "q_skip": q_skip,
                    "q_verify": q_verify,
                    "action": action,
                    "actual_tokens_after_action": cost,
                }
            )
            prefix += action
        result = _task_result(
            policy=VARIANTS[variant],
            variant=variant,
            seed=seed,
            fraction=fraction,
            task_key=key,
            dataset=tree.datasets[row],
            sequence=prefix,
            tree=tree,
            row=row,
            fold=fold,
        )
        if result["teacher_tokens"] != completed_cost:
            raise AssertionError("Replay did not visit the reported trajectory")
        results.append(result)
    if cap - remaining != sum(row["teacher_tokens"] for row in results) or remaining < 0:
        raise AssertionError("Strict global Teacher ledger failed")
    return results, traces
