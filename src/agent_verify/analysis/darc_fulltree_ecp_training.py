"""Training, counterfactual tree DP, and online primal-dual replay for ECP."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from agent_verify.analysis.darc_data import EncodedDARC
from agent_verify.analysis.darc_fulltree_data import PREFIX_INDEX, PREFIXES, SEQUENCES, FullTreeDataset
from agent_verify.analysis.darc_fulltree_ecp_model import (
    ECPPolicyCheckpoint,
    ecp_base_arrays,
    ecp_network_class,
    ecp_policy_batch,
)
from agent_verify.analysis.darc_fulltree_objective import state_reach_probabilities
from agent_verify.analysis.darc_fulltree_training import (
    _anchor_by_state,
    _atomic_torch_save,
    _metadata_statistics,
)
from agent_verify.analysis.darc_model import select_device, set_determinism
from agent_verify.analysis.darc_v04_data import MultiHistoryState

SEQ_INDEX = {seq: idx for idx, seq in enumerate(SEQUENCES)}


def _probe_statistics(probes: np.ndarray, train_tree: FullTreeDataset) -> tuple[np.ndarray, np.ndarray]:
    rows = probes[train_tree.state_indices.reshape(-1)]
    mean = rows.mean(axis=0).astype(np.float32)
    scale = rows.std(axis=0).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    return mean, scale


def exact_counterfactual_dp(
    verify_prob: torch.Tensor,
    outcomes: torch.Tensor,
    edge_tokens: torch.Tensor,
    token_price: float,
) -> dict[str, torch.Tensor]:
    """Compute exact backward DP counterfactual Q-values, advantages, and coupled harm/help targets."""
    batch = verify_prob.shape[0]
    dtype = verify_prob.dtype
    device = verify_prob.device

    q_acc_s = torch.zeros((batch, 7), dtype=dtype, device=device)
    q_acc_v = torch.zeros((batch, 7), dtype=dtype, device=device)
    v_acc = torch.zeros((batch, 7), dtype=dtype, device=device)
    q_cost_s = torch.zeros((batch, 7), dtype=dtype, device=device)
    q_cost_v = torch.zeros((batch, 7), dtype=dtype, device=device)
    v_cost = torch.zeros((batch, 7), dtype=dtype, device=device)
    coupled_helpful = torch.zeros((batch, 7), dtype=dtype, device=device)
    coupled_harmful = torch.zeros((batch, 7), dtype=dtype, device=device)

    # Depth 2 leaves: SS (3), SV (4), VS (5), VV (6)
    for prefix in ("SS", "SV", "VS", "VV"):
        idx = PREFIX_INDEX[prefix]
        p = verify_prob[:, idx]
        ys = outcomes[:, SEQ_INDEX[prefix + "S"]]
        yv = outcomes[:, SEQ_INDEX[prefix + "V"]]
        q_acc_s[:, idx] = ys
        q_acc_v[:, idx] = yv
        v_acc[:, idx] = (1.0 - p) * ys + p * yv
        q_cost_s[:, idx] = 0.0
        q_cost_v[:, idx] = edge_tokens[:, idx]
        v_cost[:, idx] = p * edge_tokens[:, idx]
        coupled_helpful[:, idx] = (yv - ys).clamp(min=0.0)
        coupled_harmful[:, idx] = (ys - yv).clamp(min=0.0)

    # Depth 1 prefixes: S (1), V (2)
    for prefix in ("S", "V"):
        idx = PREFIX_INDEX[prefix]
        cs = PREFIX_INDEX[prefix + "S"]
        cv = PREFIX_INDEX[prefix + "V"]
        p = verify_prob[:, idx]
        q_acc_s[:, idx] = v_acc[:, cs]
        q_acc_v[:, idx] = v_acc[:, cv]
        v_acc[:, idx] = (1.0 - p) * v_acc[:, cs] + p * v_acc[:, cv]
        q_cost_s[:, idx] = v_cost[:, cs]
        q_cost_v[:, idx] = edge_tokens[:, idx] + v_cost[:, cv]
        v_cost[:, idx] = (1.0 - p) * q_cost_s[:, idx] + p * q_cost_v[:, idx]
        # Coupled counterfactual weighted by baseline continuation p_cs
        p_cs = verify_prob[:, cs]
        for suffix, w in (("S", 1.0 - p_cs), ("V", p_cs)):
            ys = outcomes[:, SEQ_INDEX[prefix + "S" + suffix]]
            yv = outcomes[:, SEQ_INDEX[prefix + "V" + suffix]]
            coupled_helpful[:, idx] += w * (yv - ys).clamp(min=0.0)
            coupled_harmful[:, idx] += w * (ys - yv).clamp(min=0.0)

    # Depth 0 root: "" (0)
    idx = 0
    cs, cv = PREFIX_INDEX["S"], PREFIX_INDEX["V"]
    p = verify_prob[:, idx]
    q_acc_s[:, idx] = v_acc[:, cs]
    q_acc_v[:, idx] = v_acc[:, cv]
    v_acc[:, idx] = (1.0 - p) * v_acc[:, cs] + p * v_acc[:, cv]
    q_cost_s[:, idx] = v_cost[:, cs]
    q_cost_v[:, idx] = edge_tokens[:, idx] + v_cost[:, cv]
    v_cost[:, idx] = (1.0 - p) * q_cost_s[:, idx] + p * q_cost_v[:, idx]
    p_s = verify_prob[:, cs]
    p_ss = verify_prob[:, PREFIX_INDEX["SS"]]
    p_sv = verify_prob[:, PREFIX_INDEX["SV"]]
    suffix_weights = (
        ("SS", (1.0 - p_s) * (1.0 - p_ss)),
        ("SV", (1.0 - p_s) * p_ss),
        ("VS", p_s * (1.0 - p_sv)),
        ("VV", p_s * p_sv),
    )
    for suffix, w in suffix_weights:
        ys = outcomes[:, SEQ_INDEX["S" + suffix]]
        yv = outcomes[:, SEQ_INDEX["V" + suffix]]
        coupled_helpful[:, idx] += w * (yv - ys).clamp(min=0.0)
        coupled_harmful[:, idx] += w * (ys - yv).clamp(min=0.0)

    q_util_s = q_acc_s - token_price * q_cost_s
    q_util_v = q_acc_v - token_price * q_cost_v
    v_util = (1.0 - verify_prob) * q_util_s + verify_prob * q_util_v
    adv_v = q_util_v - v_util
    adv_s = q_util_s - v_util
    reach = state_reach_probabilities(verify_prob)

    return {
        "q_acc_s": q_acc_s,
        "q_acc_v": q_acc_v,
        "v_acc": v_acc,
        "q_cost_s": q_cost_s,
        "q_cost_v": q_cost_v,
        "v_cost": v_cost,
        "q_util_s": q_util_s,
        "q_util_v": q_util_v,
        "v_util": v_util,
        "adv_v": adv_v,
        "adv_s": adv_s,
        "reach": reach,
        "coupled_helpful": coupled_helpful.clamp(0.0, 1.0),
        "coupled_harmful": coupled_harmful.clamp(0.0, 1.0),
    }


def _counterfactual_score_arrays(
    outputs: dict[str, torch.Tensor], harm_penalty: float = 1.5
) -> tuple[np.ndarray, np.ndarray]:
    """Return (delta_v, predicted_edge_tokens) from network counterfactual heads."""
    q_s = torch.sigmoid(outputs["q_skip_logits"])
    q_v = torch.sigmoid(outputs["q_verify_logits"])
    p_help = torch.sigmoid(outputs["helpful_logits"])
    p_harm = torch.sigmoid(outputs["harmful_logits"])
    delta_v = 0.5 * (q_v - q_s) + 0.5 * (p_help - float(harm_penalty) * p_harm)
    pred_tokens = 1000.0 * torch.clamp(torch.expm1(outputs["log_cost"]), min=0.2)
    return delta_v.detach().cpu().numpy(), pred_tokens.detach().cpu().numpy()


def _simulate_fold_allocation(
    delta_v: np.ndarray,  # [N, 7]
    pred_tokens: np.ndarray,  # [N, 7]
    outcomes: np.ndarray,  # [N, 8]
    edge_tokens: np.ndarray,  # [N, 7]
    *,
    vpt_threshold: float,
    net_gain_floor: float,
    cp3_only: bool,
    budget_tokens: float | None = None,
) -> tuple[float, float]:
    """Simulate deterministic VPT allocation on training fold trees."""
    n_tasks = delta_v.shape[0]
    vpt = delta_v / np.maximum(pred_tokens / 1000.0, 0.25)
    remaining = float(budget_tokens) if budget_tokens is not None else float("inf")
    correct = 0.0
    spent = 0.0
    for row in range(n_tasks):
        prefix = ""
        while len(prefix) < 3:
            idx = PREFIX_INDEX[prefix]
            allowed = (len(prefix) == 2) if cp3_only else True
            take_v = (
                allowed
                and delta_v[row, idx] > net_gain_floor
                and vpt[row, idx] >= vpt_threshold
                and remaining >= edge_tokens[row, idx]
            )
            action = "V" if take_v else "S"
            if take_v:
                cost = float(edge_tokens[row, idx])
                spent += cost
                remaining -= cost
            prefix += action
        correct += float(outcomes[row, SEQ_INDEX[prefix]])
    return correct / max(n_tasks, 1), spent


def _calibrate_shadow_prices(
    model: Any,
    arrays: dict[str, np.ndarray],
    train_tree: FullTreeDataset,
    *,
    reference_budget: float,
    fractions: list[float],
    harm_penalty: float,
    cp3_only: bool,
    device: Any,
) -> dict[str, dict[str, float]]:
    """Calibrate per-budget Value-per-Token shadow price & safety floor ONLY on training fold."""
    model.eval()
    n_tasks = len(train_tree.task_keys)
    # Use a fixed mid-scale allowance (0.5 * ref) to evaluate budget-agnostic counterfactual heads.
    allowance = np.full(n_tasks * 7, 0.5 * reference_budget, dtype=np.float32)
    with torch.inference_mode():
        batch = ecp_policy_batch(
            arrays,
            train_tree.state_indices.reshape(-1),
            allowance,
            reference_budget=reference_budget,
            device=device,
        )
        outputs = model(batch)
        delta_v, pred_tokens = _counterfactual_score_arrays(outputs, harm_penalty=harm_penalty)
    delta_v = delta_v.reshape(n_tasks, 7)
    pred_tokens = pred_tokens.reshape(n_tasks, 7)
    vpt = delta_v / np.maximum(pred_tokens / 1000.0, 0.25)

    # First pick safety floor net_gain_floor on unconstrained training utility.
    best_floor = 0.0
    best_score = -1e9
    for floor in (-0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04):
        acc, spent = _simulate_fold_allocation(
            delta_v,
            pred_tokens,
            train_tree.outcomes,
            train_tree.edge_tokens,
            vpt_threshold=0.0,
            net_gain_floor=floor,
            cp3_only=cp3_only,
            budget_tokens=None,
        )
        score = acc - 1e-6 * (spent / max(n_tasks, 1))
        if score > best_score:
            best_score = score
            best_floor = floor

    _, unconstrained_spent = _simulate_fold_allocation(
        delta_v,
        pred_tokens,
        train_tree.outcomes,
        train_tree.edge_tokens,
        vpt_threshold=-1e9,
        net_gain_floor=best_floor,
        cp3_only=cp3_only,
        budget_tokens=None,
    )

    # Build sorted candidate VPT thresholds spanning both positive and full VPT range.
    all_vpt = np.sort(vpt.reshape(-1))
    pos_vpt = np.sort(vpt[delta_v > best_floor])
    quantiles = np.linspace(0.0, 0.99, 60)
    cand_set = {0.0, *(float(np.quantile(all_vpt, q)) for q in quantiles)}
    if len(pos_vpt) > 0:
        cand_set.update(float(np.quantile(pos_vpt, q)) for q in quantiles)
    grid = sorted(cand_set)
    floor_candidates = sorted({best_floor, min(best_floor, 0.0), -0.05})

    calibrations: dict[str, dict[str, float]] = {}
    for fraction in fractions:
        key = f"{fraction:g}"
        if fraction <= 0.0:
            calibrations[key] = {
                "vpt_threshold": 1e9,
                "net_gain_floor": best_floor,
                "harm_penalty": float(harm_penalty),
                "is_binding": 0.0,
            }
            continue
        target_total = float(fraction) * reference_budget * n_tasks
        best_th = 0.0
        best_fl = best_floor
        best_util = -1e9
        best_spent = 0.0
        for fl in floor_candidates:
            for th in grid:
                acc, spent = _simulate_fold_allocation(
                    delta_v,
                    pred_tokens,
                    train_tree.outcomes,
                    train_tree.edge_tokens,
                    vpt_threshold=th,
                    net_gain_floor=fl,
                    cp3_only=cp3_only,
                    budget_tokens=target_total,
                )
                util = acc - 5e-7 * (spent / max(n_tasks, 1))
                if util > best_util:
                    best_util = util
                    best_th = th
                    best_fl = fl
                    best_spent = spent
        is_binding = float(unconstrained_spent > target_total or best_spent >= 0.85 * target_total)
        calibrations[key] = {
            "vpt_threshold": float(best_th),
            "net_gain_floor": float(best_fl),
            "harm_penalty": float(harm_penalty),
            "is_binding": is_binding,
        }
    return calibrations


def _update_ecp_batch(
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
    cp3_only: bool,
    update_cf: bool = True,
) -> dict[str, float]:
    device = batch["metadata"].device
    outcomes = torch.as_tensor(tree.outcomes, device=device)
    edge_tokens = torch.as_tensor(tree.edge_tokens, device=device)
    edge_target_log = torch.log1p(edge_tokens / 1000.0)

    model.eval()
    with torch.no_grad():
        old_out = model(batch)
        old_logits = old_out["logits"].reshape(-1, 7)
        if cp3_only:
            old_logits[:, :3] = -20.0
        old_probs = old_logits.sigmoid()
        dp = exact_counterfactual_dp(old_probs, outcomes, edge_tokens, token_price)

    clip_ratio = float(settings.get("clip_ratio", 0.2))
    updates = int(settings.get("updates_per_rollout", 4))
    critic_weight = float(settings.get("critic_weight", 0.5))
    cf_weight = float(settings.get("cf_weight", 1.0))
    cost_weight = float(settings.get("cost_weight", 0.25))
    ls = float(settings.get("cf_label_smoothing", 0.05))

    def _smooth(target: torch.Tensor) -> torch.Tensor:
        return target * (1.0 - ls) + 0.5 * ls

    model.train()
    losses: list[torch.Tensor] = []
    for upd_idx in range(updates):
        out = model(batch)
        logits = out["logits"].reshape(-1, 7)
        if cp3_only:
            logits = logits.clone()
            logits[:, :3] = -20.0
        probs = logits.sigmoid()

        # Tree-exact reach-weighted PPO surrogate over both Verify and Skip branches
        eps = 1e-6
        old_p = old_probs.clamp(eps, 1.0 - eps)
        new_p = probs.clamp(eps, 1.0 - eps)
        ratio_v = new_p / old_p
        ratio_s = (1.0 - new_p) / (1.0 - old_p)

        surr_v = torch.minimum(
            ratio_v * dp["adv_v"], ratio_v.clamp(1.0 - clip_ratio, 1.0 + clip_ratio) * dp["adv_v"]
        )
        surr_s = torch.minimum(
            ratio_s * dp["adv_s"], ratio_s.clamp(1.0 - clip_ratio, 1.0 + clip_ratio) * dp["adv_s"]
        )
        # Weight by reach probability; if cp3_only, focus policy gradient on CP3 (indices 3..6)
        reach = dp["reach"]
        if cp3_only:
            mask = torch.tensor([0, 0, 0, 1, 1, 1, 1], dtype=reach.dtype, device=device)
            reach_w = reach * mask
        else:
            reach_w = reach
        actor_loss = -(reach_w * (old_p * surr_v + (1.0 - old_p) * surr_s)).sum(dim=1).mean()

        critic_loss = F.mse_loss(out["value"].reshape(-1, 7), dp["v_util"])

        # Update counterfactual & cost heads once per task batch per epoch to prevent memorization.
        if update_cf and upd_idx == 0:
            q_s_loss = F.binary_cross_entropy_with_logits(
                out["q_skip_logits"].reshape(-1, 7), _smooth(dp["q_acc_s"])
            )
            q_v_loss = F.binary_cross_entropy_with_logits(
                out["q_verify_logits"].reshape(-1, 7), _smooth(dp["q_acc_v"])
            )
            help_loss = F.binary_cross_entropy_with_logits(
                out["helpful_logits"].reshape(-1, 7), _smooth(dp["coupled_helpful"])
            )
            harm_loss = F.binary_cross_entropy_with_logits(
                out["harmful_logits"].reshape(-1, 7), _smooth(dp["coupled_harmful"])
            )
            cost_loss = F.smooth_l1_loss(out["log_cost"].reshape(-1, 7), edge_target_log)
            cf_loss = 0.5 * (q_s_loss + q_v_loss) + 0.75 * (help_loss + harm_loss)
        else:
            cf_loss = probs.new_zeros(())
            cost_loss = probs.new_zeros(())

        p_clamp = probs.clamp(eps, 1.0 - eps)
        entropy_per_state = -(p_clamp * torch.log(p_clamp) + (1.0 - p_clamp) * torch.log(1.0 - p_clamp))
        expected_entropy = (reach_w * entropy_per_state).sum(dim=1).mean() / 3.0
        kl = probs.new_zeros(())
        if anchor_state is not None:
            q_anchor = anchor_state.unsqueeze(0).clamp(eps, 1.0 - eps)
            kl_per_state = p_clamp * torch.log(p_clamp / q_anchor) + (1.0 - p_clamp) * torch.log(
                (1.0 - p_clamp) / (1.0 - q_anchor)
            )
            kl = (reach_w * kl_per_state).sum(dim=1).mean() / 3.0

        loss = (
            actor_loss
            + critic_weight * critic_loss
            + cf_weight * cf_loss
            + cost_weight * cost_loss
            + kl_weight * kl
            - entropy_weight * expected_entropy
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), gradient_clip, error_if_nonfinite=True
        )
        optimizer.step()
        losses.append(
            torch.stack((loss.detach(), actor_loss.detach(), cf_loss.detach(), cost_loss.detach(), grad_norm.detach()))
        )

    loss_m, actor_m, cf_m, cost_m, grad_m = torch.stack(losses).mean(dim=0).tolist()
    return {
        "loss": loss_m,
        "actor_loss": actor_m,
        "cf_loss": cf_m,
        "cost_loss": cost_m,
        "gradient_norm": grad_m,
        "expected_accuracy": float(dp["v_acc"][:, 0].mean()),
        "expected_tokens": float(dp["v_cost"][:, 0].mean()),
    }


def train_ecp_policy(
    *,
    algorithm: str,
    settings: dict[str, Any],
    experiment_id: str,
    all_states: list[MultiHistoryState],
    encoded: EncodedDARC,
    probes: np.ndarray,
    train_tree: FullTreeDataset,
    params: dict[str, Any],
    optimization: dict[str, Any],
    anchor: dict[str, Any],
    variant: str,
    use_probes: bool,
    cp3_only: bool,
    reference_budget: float,
    eval_fractions: list[float],
    seed: int,
    fold: int,
    device_name: str,
    deterministic: bool,
    checkpoint_path: Path,
    last_path: Path,
    resume: bool,
    progress: dict[str, Any],
) -> ECPPolicyCheckpoint:
    """Train one fold/seed ECP policy checkpoint with exact tree DP & counterfactual heads."""
    fold_seed = seed + (fold + 1) * 10_007
    set_determinism(fold_seed, deterministic)
    device = select_device(device_name)

    meta_mean, meta_scale = _metadata_statistics(encoded, train_tree)
    probe_mean, probe_scale = _probe_statistics(probes, train_tree)
    arrays = ecp_base_arrays(
        encoded, all_states, probes, meta_mean, meta_scale, probe_mean, probe_scale, device=device
    )

    model = ecp_network_class()(
        encoded.task.shape[1],
        encoded.metadata.shape[1],
        probes.shape[1],
        params,
        use_probes=use_probes,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
    )
    fractions = [float(f) for f in optimization["train_budget_fractions"]]
    multipliers = {f"{fraction:g}": float(optimization["initial_lagrange"]) for fraction in fractions}
    anchor_state = _anchor_by_state(torch, anchor, device) if variant == "cp3_anchor" else None
    warm_epochs = int(anchor["pretrain_epochs"]) if anchor_state is not None else 0

    history: list[dict[str, Any]] = []
    identity = (experiment_id, algorithm, variant, use_probes, cp3_only, seed, fold, train_tree.task_keys)
    if resume and last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError(f"Incompatible ECP training state in {last_path}")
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
        desc=f"{algorithm} s{seed} f{fold}",
        unit="epoch",
        disable=not progress.get("tqdm", True),
        leave=False,
        dynamic_ncols=True,
    )
    for epoch in bar:
        epoch_seed = fold_seed * 1000 + epoch
        torch.manual_seed(epoch_seed)
        order = np.random.default_rng(epoch_seed).permutation(len(train_tree.task_keys))
        warm = epoch < warm_epochs
        stats: dict[str, list[float]] = {}
        costs = {f"{fraction:g}": [] for fraction in fractions}

        for offset in range(0, len(order), batch_size):
            tree = train_tree.subset(order[offset : offset + batch_size])
            if warm:
                target = 0.5 * reference_budget
                batch = ecp_policy_batch(
                    arrays,
                    tree.state_indices.reshape(-1),
                    tree.remaining_allowance(target).reshape(-1),
                    reference_budget=reference_budget,
                    device=device,
                )
                model.train()
                out = model(batch)
                logits = out["logits"].reshape(-1, 7)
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
                for metric, value in metrics.items():
                    stats.setdefault(metric, []).append(value)
                continue

            for frac_idx, fraction in enumerate(fractions):
                target = fraction * reference_budget
                batch = ecp_policy_batch(
                    arrays,
                    tree.state_indices.reshape(-1),
                    tree.remaining_allowance(target).reshape(-1),
                    reference_budget=reference_budget,
                    device=device,
                )
                key = f"{fraction:g}"
                metrics = _update_ecp_batch(
                    model,
                    optimizer,
                    batch,
                    tree,
                    algorithm=algorithm,
                    settings=settings,
                    anchor_state=anchor_state,
                    kl_weight=float(anchor["kl_weight"]) if anchor_state is not None else 0.0,
                    entropy_weight=float(optimization["entropy_weight"]),
                    token_price=multipliers[key] / max(reference_budget, 1.0),
                    gradient_clip=gradient_clip,
                    cp3_only=cp3_only,
                    update_cf=(frac_idx == 0),
                )
                costs[key].append((metrics["expected_tokens"], len(tree.task_keys)))
                for metric, value in metrics.items():
                    stats.setdefault(metric, []).append(value)

        if not warm and optimization["learn_lagrange"]:
            for fraction in fractions:
                key = f"{fraction:g}"
                observed, weights = zip(*costs[key], strict=True)
                normalized_gap = (
                    np.average(observed, weights=weights) / max(reference_budget, 1.0) - fraction
                )
                multipliers[key] = float(
                    np.clip(
                        multipliers[key] + optimization["dual_learning_rate"] * normalized_gap,
                        0.0,
                        optimization["max_lagrange"],
                    )
                )

        epoch_metrics = {k: float(np.mean(v)) for k, v in stats.items()}
        history.append(
            {
                "algorithm": algorithm,
                "variant": variant,
                "seed": seed,
                "fold": fold,
                "stage": "anchor" if warm else "main",
                "epoch": epoch + 1,
                "elapsed_seconds": time.perf_counter() - started,
                **epoch_metrics,
            }
        )
        bar.set_postfix(
            loss=f"{epoch_metrics['loss']:.4f}",
            acc=f"{epoch_metrics.get('expected_accuracy', 0.0) * 100:.1f}%",
            tok=f"{epoch_metrics.get('expected_tokens', 0.0):.0f}",
        )
        save_every = max(1, int(progress.get("save_every_n_epochs", 10)))
        if (epoch + 1) % save_every == 0 or (epoch + 1) == epochs:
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

    shadow_calibrations = _calibrate_shadow_prices(
        model,
        arrays,
        train_tree,
        reference_budget=reference_budget,
        fractions=eval_fractions,
        harm_penalty=float(settings.get("harm_penalty", 1.5)),
        cp3_only=cp3_only,
        device=device,
    )
    checkpoint = ECPPolicyCheckpoint(
        state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
        embedding_dim=encoded.task.shape[1],
        metadata_dim=encoded.metadata.shape[1],
        probe_dim=probes.shape[1],
        params=params,
        reference_budget=reference_budget,
        metadata_mean=meta_mean,
        metadata_scale=meta_scale,
        probe_mean=probe_mean,
        probe_scale=probe_scale,
        algorithm=algorithm,
        variant=variant,
        use_probes=use_probes,
        cp3_only=cp3_only,
        seed=seed,
        fold=fold,
        history=tuple(history),
        lagrange_multipliers=multipliers,
        shadow_calibrations=shadow_calibrations,
    )
    temporary = checkpoint_path.with_suffix(".pt.tmp")
    checkpoint.save(temporary)
    temporary.replace(checkpoint_path)
    return checkpoint


def _stable_order(keys: tuple[str, ...], seed: int) -> list[str]:
    return sorted(keys, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).hexdigest())


def strict_ecp_replay(
    *,
    policy_label: str,
    mode: str,  # "ppo" or "alloc"
    seed: int,
    fraction: float,
    folds: dict[str, int],
    checkpoints: dict[int, ECPPolicyCheckpoint],
    encoded: EncodedDARC,
    all_states: list[MultiHistoryState],
    probes: np.ndarray,
    tree: FullTreeDataset,
    hard_reserve: int,
    reference_budget: float,
    device_name: str,
    ppo_threshold: float = 0.50,
    dual_pace_lr: float = 0.15,
) -> list[dict[str, Any]]:
    """Run strict global-budget counterfactual replay on held-out fold checkpoints."""
    total_budget = int(round(fraction * reference_budget * len(tree.task_keys)))
    remaining_global = total_budget
    key_to_row = {key: index for index, key in enumerate(tree.task_keys)}

    runtimes: dict[int, dict[str, Any]] = {}
    calib_key = f"{fraction:g}"
    precomputed_delta_v = np.zeros((len(tree.task_keys), 7), dtype=np.float32)
    precomputed_pred_tok = np.zeros((len(tree.task_keys), 7), dtype=np.float32)

    for fold_id, ckpt in checkpoints.items():
        network, device = ckpt.instantiate(device_name)
        arrays = ecp_base_arrays(
            encoded,
            all_states,
            probes,
            ckpt.metadata_mean,
            ckpt.metadata_scale,
            ckpt.probe_mean,
            ckpt.probe_scale,
            device=device,
        )
        runtimes[fold_id] = {"ckpt": ckpt, "net": network, "device": device, "arrays": arrays}
        if mode == "alloc":
            fold_rows = [i for i, k in enumerate(tree.task_keys) if folds[k] == fold_id]
            if fold_rows:
                idx = tree.state_indices[fold_rows].reshape(-1)
                allow = np.full(len(idx), 0.5 * ckpt.reference_budget, dtype=np.float32)
                batch = ecp_policy_batch(
                    arrays, idx, allow, reference_budget=ckpt.reference_budget, device=device
                )
                cal = ckpt.shadow_calibrations.get(
                    calib_key, {"vpt_threshold": 0.0, "net_gain_floor": 0.0, "harm_penalty": 1.5}
                )
                with torch.inference_mode():
                    out = network(batch)
                    dv_arr, tok_arr = _counterfactual_score_arrays(
                        out, harm_penalty=cal["harm_penalty"]
                    )
                precomputed_delta_v[fold_rows] = dv_arr.reshape(len(fold_rows), 7)
                precomputed_pred_tok[fold_rows] = tok_arr.reshape(len(fold_rows), 7)

    order = _stable_order(tree.task_keys, seed)
    n_total = len(order)
    # Initial fold-averaged shadow threshold for alloc mode (no test info used)
    init_thresholds = [
        rt["ckpt"].shadow_calibrations.get(calib_key, {"vpt_threshold": 0.0})["vpt_threshold"]
        for rt in runtimes.values()
    ]
    is_binding = any(
        rt["ckpt"].shadow_calibrations.get(calib_key, {}).get("is_binding", 0.0) > 0.5
        for rt in runtimes.values()
    )
    lambda_t = float(np.mean(init_thresholds))
    base_lambda = lambda_t
    spent_so_far = 0

    results: list[dict[str, Any]] = []
    for task_position, key in enumerate(order):
        row = key_to_row[key]
        fold_id = folds[key]
        rt = runtimes[fold_id]
        ckpt: ECPPolicyCheckpoint = rt["ckpt"]
        tasks_remaining = n_total - task_position
        cal = ckpt.shadow_calibrations.get(
            calib_key, {"vpt_threshold": 0.0, "net_gain_floor": 0.0, "harm_penalty": 1.5}
        )

        prefix = ""
        while len(prefix) < 3:
            col = PREFIX_INDEX[prefix]
            allowed_cp = (len(prefix) == 2) if ckpt.cp3_only else True
            if mode == "ppo":
                state_idx = int(tree.state_indices[row, col])
                allowance = min(remaining_global / tasks_remaining, ckpt.reference_budget)
                batch = ecp_policy_batch(
                    rt["arrays"],
                    np.asarray([state_idx], dtype=np.int64),
                    np.asarray([max(allowance, 0.0)], dtype=np.float32),
                    reference_budget=ckpt.reference_budget,
                    device=rt["device"],
                )
                with torch.inference_mode():
                    out = rt["net"](batch)
                    prob = float(torch.sigmoid(out["logits"])[0].cpu())
                take_v = allowed_cp and prob >= ppo_threshold and remaining_global >= hard_reserve
            else:
                delta_v = float(precomputed_delta_v[row, col])
                pred_tok = float(precomputed_pred_tok[row, col])
                vpt = delta_v / max(pred_tok / 1000.0, 0.25)
                take_v = (
                    allowed_cp
                    and delta_v > cal["net_gain_floor"]
                    and vpt >= lambda_t
                    and remaining_global >= hard_reserve
                )

            action = "V" if take_v else "S"
            if take_v:
                cost = int(tree.edge_tokens[row, col])
                if cost > hard_reserve or cost > remaining_global:
                    raise AssertionError("Strict admission contract failed")
                remaining_global -= cost
                spent_so_far += cost
            prefix += action

        if mode == "alloc" and total_budget > 0 and is_binding:
            # Online primal-dual pacing when budget is binding: compare spend vs uniform pace
            expected_spent = total_budget * ((task_position + 1) / n_total)
            pace_error = (spent_so_far - expected_spent) / max(total_budget, 1)
            lambda_t = float(
                np.clip(
                    lambda_t + dual_pace_lr * pace_error,
                    max(0.0, base_lambda * 0.25),
                    max(base_lambda * 4.0, 1.0),
                )
            )

        outcomes_row = tree.outcomes[row]
        seq_idx = SEQ_INDEX[prefix]
        actual = int(outcomes_row[seq_idx])
        helpful = harmful = no_change = 0
        for cp, act in enumerate(prefix):
            if act != "V":
                continue
            alt = prefix[:cp] + "S" + prefix[cp + 1 :]
            delta = actual - int(outcomes_row[SEQ_INDEX[alt]])
            helpful += delta > 0
            harmful += delta < 0
            no_change += delta == 0

        results.append(
            {
                "policy": policy_label,
                "algorithm": ckpt.algorithm,
                "variant": ckpt.variant,
                "seed": seed,
                "budget_fraction": fraction,
                "task_key": key,
                "dataset": tree.datasets[row],
                "fold": fold_id,
                "sequence": prefix,
                "correct": actual,
                "teacher_tokens": int(tree.trajectory_tokens[row, seq_idx]),
                "teacher_calls": prefix.count("V"),
                "cp1_calls": int(prefix[0] == "V"),
                "cp2_calls": int(prefix[1] == "V"),
                "cp3_calls": int(prefix[2] == "V"),
                "helpful_calls": helpful,
                "harmful_calls": harmful,
                "no_change_calls": no_change,
            }
        )

    if sum(int(r["teacher_tokens"]) for r in results) > total_budget:
        raise AssertionError("ECP deterministic replay exceeded global budget")
    return results
