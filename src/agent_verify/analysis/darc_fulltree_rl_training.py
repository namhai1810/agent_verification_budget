"""Sampled PPO, GRPO, and A2C over the cached three-decision Full-8 simulator."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from agent_verify.analysis.darc_data import EncodedDARC
from agent_verify.analysis.darc_fulltree_data import PREFIX_INDEX, SEQUENCES, FullTreeDataset
from agent_verify.analysis.darc_fulltree_model import (
    FullTreePolicyCheckpoint,
    base_arrays,
    network_class,
    policy_batch,
)
from agent_verify.analysis.darc_fulltree_objective import trajectory_probabilities
from agent_verify.analysis.darc_fulltree_training import (
    _anchor_by_state,
    _atomic_torch_save,
    _metadata_statistics,
)
from agent_verify.analysis.darc_model import select_device, set_determinism
from agent_verify.analysis.darc_v04_data import MultiHistoryState

PATH_STATES = tuple(tuple(PREFIX_INDEX[seq[:i]] for i in range(3)) for seq in SEQUENCES)
PATH_ACTIONS = tuple(tuple(int(action == "V") for action in seq) for seq in SEQUENCES)


def _chosen_log_probability(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    return -F.binary_cross_entropy_with_logits(logits, actions, reduction="none")


def clipped_loss(new: torch.Tensor, old: torch.Tensor, advantage: torch.Tensor, clip: float) -> torch.Tensor:
    ratio = (new - old).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()


def group_advantage(utility: torch.Tensor) -> torch.Tensor:
    """Center and scale sampled trajectory returns within each task and budget."""
    center = utility.mean(dim=1, keepdim=True)
    scale = utility.std(dim=1, correction=0, keepdim=True)
    return (utility - center) / scale.clamp_min(1e-6)


def sample_paths(
    logits: torch.Tensor,
    outcomes: torch.Tensor,
    edges: torch.Tensor,
    *,
    group_size: int,
    token_price: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw continuations before looking up their outcomes or charged edge costs."""
    device = logits.device
    leaves = torch.multinomial(
        trajectory_probabilities(logits.sigmoid()), group_size, replacement=True, generator=generator
    )
    states = torch.as_tensor(PATH_STATES, device=device)[leaves]
    actions = torch.as_tensor(PATH_ACTIONS, dtype=logits.dtype, device=device)[leaves]
    rows = torch.arange(len(logits), device=device)[:, None, None]
    spent = edges[rows, states] * actions
    correctness = outcomes.gather(1, leaves)
    reward = -token_price * spent
    reward[..., -1] += correctness
    returns = reward.flip((-1,)).cumsum(dim=-1).flip((-1,))
    return states, actions, returns, correctness, spent.sum(dim=-1)


def _update_rollout(
    model: Any,
    optimizer: Any,
    batch: dict[str, Any],
    tree: FullTreeDataset,
    *,
    algorithm: str,
    settings: dict[str, Any],
    anchor_state: torch.Tensor | None,
    kl_weight: float,
    entropy_weight: float,
    token_price: float,
    gradient_clip: float,
    generator: torch.Generator,
) -> dict[str, float]:
    use_critic = algorithm != "grpo"
    model.eval()  # The rollout and update score the same policy without dropout noise in the ratio.
    with torch.no_grad():
        if use_critic:
            old_logits, old_values = model(batch, return_value=True)
            old_values = old_values.reshape(-1, 7)
        else:
            old_logits = model(batch)
        old_logits = old_logits.reshape(-1, 7)
        states, actions, returns, correct, spent = sample_paths(
            old_logits,
            torch.as_tensor(tree.outcomes, device=old_logits.device),
            torch.as_tensor(tree.edge_tokens, device=old_logits.device),
            group_size=int(settings["group_size"]),
            token_price=token_price,
            generator=generator,
        )
        rows = torch.arange(len(old_logits), device=old_logits.device)[:, None, None]
        old_logp = _chosen_log_probability(old_logits[rows, states], actions)
        if use_critic:
            advantage = returns - old_values[rows, states]
        else:
            advantage = group_advantage(returns[..., 0]).unsqueeze(-1)

    losses = []
    for _ in range(int(settings["updates_per_rollout"])):
        if use_critic:
            logits, values = model(batch, return_value=True)
            critic_loss = F.mse_loss(values.reshape(-1, 7)[rows, states], returns)
        else:
            logits = model(batch)
            critic_loss = logits.new_zeros(())
        selected_logits = logits.reshape(-1, 7)[rows, states]
        logp = _chosen_log_probability(selected_logits, actions)
        if algorithm == "a2c":
            actor_loss = -(logp * advantage).mean()
        else:
            actor_loss = clipped_loss(logp, old_logp, advantage, float(settings["clip_ratio"]))
        probability = selected_logits.sigmoid()
        entropy = F.binary_cross_entropy_with_logits(selected_logits, probability)
        kl = probability.new_zeros(())
        if anchor_state is not None:
            cross_entropy = F.binary_cross_entropy(anchor_state[states], probability)
            kl = cross_entropy - entropy
        loss = (
            actor_loss
            + float(settings["critic_weight"]) * critic_loss
            + kl_weight * kl
            - entropy_weight * entropy
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
        optimizer.step()
        losses.append(
            torch.stack((loss.detach(), actor_loss.detach(), critic_loss.detach(), grad_norm.detach()))
        )
    loss, actor_loss, critic_loss, grad = torch.stack(losses).mean(dim=0).tolist()
    return {
        "loss": loss,
        "actor_loss": actor_loss,
        "critic_loss": critic_loss,
        "gradient_norm": grad,
        "rollout_accuracy": float(correct.mean()),
        "rollout_tokens": float(spent.mean()),
        "episodes": float(correct.numel()),
        "zero_group_advantage": float((advantage == 0).all(dim=1).float().mean()) if not use_critic else 0.0,
    }


def train_sampled_policy(
    *,
    algorithm: str,
    settings: dict[str, Any],
    experiment_id: str,
    all_states: list[MultiHistoryState],
    encoded: EncodedDARC,
    train_tree: FullTreeDataset,
    params: dict[str, Any],
    optimization: dict[str, Any],
    anchor: dict[str, Any],
    variant: str,
    reference_budget: float,
    seed: int,
    fold: int,
    device_name: str,
    deterministic: bool,
    checkpoint_path: Path,
    last_path: Path,
    resume: bool,
    progress: dict[str, Any],
) -> FullTreePolicyCheckpoint:
    fold_seed = seed + (fold + 1) * 10_007
    set_determinism(fold_seed, deterministic)
    device = select_device(device_name)
    mean, scale = _metadata_statistics(encoded, train_tree)
    arrays = base_arrays(encoded, all_states, mean, scale)
    model = network_class()(
        encoded.task.shape[1], encoded.metadata.shape[1], params, with_critic=algorithm != "grpo"
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
    )
    fractions = [float(f) for f in optimization["train_budget_fractions"]]
    multipliers = {f"{fraction:g}": float(optimization["initial_lagrange"]) for fraction in fractions}
    anchor_state = _anchor_by_state(torch, anchor, device) if variant == "cp3_anchor" else None
    warm_epochs = int(anchor["pretrain_epochs"]) if anchor_state is not None else 0
    history = []
    identity = (experiment_id, algorithm, variant, seed, fold, train_tree.task_keys)
    if resume and last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError(f"Incompatible sampled-RL state in {last_path}")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        multipliers, history = saved["multipliers"], saved["history"]

    epochs = warm_epochs + int(params["epochs"])
    batch_size = int(params["task_batch_size"])
    gradient_clip = float(params["gradient_clip_norm"])
    started = time.perf_counter()
    bar = tqdm(
        range(len(history), epochs),
        initial=len(history),
        total=epochs,
        desc=f"{algorithm.upper()} {variant} s{seed} f{fold}",
        unit="epoch",
        disable=not progress.get("tqdm", True),
        dynamic_ncols=True,
    )
    for epoch in bar:
        epoch_seed = fold_seed * 1000 + epoch
        torch.manual_seed(epoch_seed)
        generator = torch.Generator(device=device).manual_seed(epoch_seed)
        order = np.random.default_rng(epoch_seed).permutation(len(train_tree.task_keys))
        warm = epoch < warm_epochs
        model.train(warm)
        stats: dict[str, list[float]] = {}
        costs = {f"{fraction:g}": [] for fraction in fractions}
        for offset in range(0, len(order), batch_size):
            tree = train_tree.subset(order[offset : offset + batch_size])
            for fraction in fractions:
                target = fraction * reference_budget
                batch = policy_batch(
                    arrays,
                    tree.state_indices.reshape(-1),
                    tree.remaining_allowance(target).reshape(-1),
                    reference_budget=reference_budget,
                    device=device,
                )
                if warm:
                    logits = model(batch).reshape(-1, 7)
                    loss = float(anchor["pretrain_weight"]) * F.binary_cross_entropy_with_logits(
                        logits, anchor_state.expand_as(logits)
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grad = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), gradient_clip, error_if_nonfinite=True
                    )
                    optimizer.step()
                    metrics = {"loss": float(loss.detach()), "gradient_norm": float(grad)}
                else:
                    key = f"{fraction:g}"
                    metrics = _update_rollout(
                        model,
                        optimizer,
                        batch,
                        tree,
                        algorithm=algorithm,
                        settings=settings,
                        anchor_state=anchor_state,
                        kl_weight=float(anchor["kl_weight"]),
                        entropy_weight=float(optimization["entropy_weight"]),
                        token_price=multipliers[key] / max(reference_budget, 1),
                        gradient_clip=gradient_clip,
                        generator=generator,
                    )
                    costs[key].append((metrics["rollout_tokens"], len(tree.task_keys)))
                for metric, value in metrics.items():
                    stats.setdefault(metric, []).append(value)
        if not warm and optimization["learn_lagrange"]:
            for fraction in fractions:
                key = f"{fraction:g}"
                observed, weights = zip(*costs[key], strict=True)
                normalized_gap = np.average(observed, weights=weights) / max(reference_budget, 1) - fraction
                multipliers[key] = float(
                    np.clip(
                        multipliers[key] + optimization["dual_learning_rate"] * normalized_gap,
                        0.0,
                        optimization["max_lagrange"],
                    )
                )
        elapsed = time.perf_counter() - started
        epoch_metrics = {
            key: float(sum(values) if key == "episodes" else np.mean(values)) for key, values in stats.items()
        }
        history.append(
            {
                "algorithm": algorithm,
                "variant": variant,
                "seed": seed,
                "fold": fold,
                "stage": "anchor" if warm else "main",
                "epoch": epoch + 1,
                "elapsed_seconds": elapsed,
                **epoch_metrics,
                **{f"lambda_{key}": value for key, value in multipliers.items()},
            }
        )
        bar.set_postfix(
            loss=f"{epoch_metrics['loss']:.4f}", tokens=f"{epoch_metrics.get('rollout_tokens', 0):.0f}"
        )
        _atomic_torch_save(
            {
                "identity": identity,
                "state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "multipliers": multipliers,
                "history": history,
            },
            last_path,
        )
    checkpoint = FullTreePolicyCheckpoint(
        state_dict={
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
            if not name.startswith("value_head.")
        },
        embedding_dim=encoded.task.shape[1],
        metadata_dim=encoded.metadata.shape[1],
        params=params,
        reference_budget=reference_budget,
        metadata_mean=mean,
        metadata_scale=scale,
        variant=variant,
        seed=seed,
        fold=fold,
        history=tuple(history),
        lagrange_multipliers=multipliers,
    )
    temporary = checkpoint_path.with_suffix(".pt.tmp")
    checkpoint.save(temporary)
    temporary.replace(checkpoint_path)
    return checkpoint
