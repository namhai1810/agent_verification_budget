"""Execution-Grounded Counterfactual Primal-Dual (ECP) network and checkpoint."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from agent_verify.analysis.darc_data import EncodedDARC
from agent_verify.analysis.darc_fulltree_model import base_arrays, policy_batch
from agent_verify.analysis.darc_model import _torch, select_device
from agent_verify.analysis.darc_v04_data import MultiHistoryState


def ecp_network_class() -> Any:
    torch = _torch()
    nn = torch.nn

    class ECPFullTreePolicy(nn.Module):
        """Two-regime full-tree policy with decomposed counterfactual & cost heads."""

        def __init__(
            self,
            embedding_dim: int,
            metadata_dim: int,
            probe_dim: int,
            params: dict[str, Any],
            *,
            use_probes: bool = True,
        ) -> None:
            super().__init__()
            self.use_probes = bool(use_probes)
            hidden = int(params.get("hidden_dim", 128))
            dropout = float(params.get("dropout", 0.15))

            self.segment_projections = nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(embedding_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
                    for _ in range(4)
                ]
            )
            self.state_fusion = nn.Sequential(
                nn.Linear(hidden * 4 + metadata_dim, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.probe_encoder = (
                nn.Sequential(
                    nn.Linear(probe_dim, hidden // 2),
                    nn.LayerNorm(hidden // 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden // 2, hidden),
                    nn.GELU(),
                )
                if self.use_probes
                else None
            )
            self.probe_gate = nn.Linear(hidden * 2, hidden) if self.use_probes else None
            self.probe_norm = nn.LayerNorm(hidden) if self.use_probes else None

            self.downstream_projection = nn.Sequential(
                nn.Linear(embedding_dim, hidden), nn.LayerNorm(hidden), nn.GELU()
            )
            self.downstream_attention = nn.MultiheadAttention(
                hidden, int(params.get("attention_heads", 4)), dropout=dropout, batch_first=True
            )
            self.context_gate = nn.Linear(hidden * 2, hidden)
            self.context_norm = nn.LayerNorm(hidden)

            self.trunk = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden // 2),
                nn.GELU(),
            )
            self.action_embedding = nn.Embedding(3, hidden // 4, padding_idx=0)
            self.action_projection = nn.Sequential(nn.Linear(hidden // 2, hidden // 2), nn.GELU())
            self.budget_projection = nn.Sequential(
                nn.Linear(3, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU()
            )
            self.joint = nn.Sequential(
                nn.Linear(3 * (hidden // 2), hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden // 2),
                nn.GELU(),
            )

            # Policy + Critic heads (for Tree-Exact Counterfactual PPO)
            self.policy_head = nn.Linear(hidden // 2, 1)
            self.value_head = nn.Linear(hidden // 2, 1)

            # Counterfactual decomposition & marginal cost heads (budget-free state representation)
            cf_in = (hidden // 2) + (hidden // 2)
            cf_dropout = float(params.get("cf_dropout", 0.25))
            self.cf_trunk = nn.Sequential(
                nn.Linear(cf_in, hidden),
                nn.GELU(),
                nn.Dropout(cf_dropout),
                nn.Linear(hidden, hidden // 2),
                nn.GELU(),
            )
            self.q_skip_head = nn.Linear(hidden // 2, 1)
            self.q_verify_head = nn.Linear(hidden // 2, 1)
            self.helpful_head = nn.Linear(hidden // 2, 1)
            self.harmful_head = nn.Linear(hidden // 2, 1)
            self.cost_head = nn.Linear(hidden // 2, 1)

        def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
            projected = [
                layer(batch[name])
                for layer, name in zip(
                    self.segment_projections,
                    ("task", "artifact", "history", "current_role"),
                    strict=True,
                )
            ]
            state = self.state_fusion(torch.cat((*projected, batch["metadata"]), dim=1))
            if self.probe_encoder is not None:
                probe_repr = self.probe_encoder(batch["probes"])
                p_gate = torch.sigmoid(self.probe_gate(torch.cat((state, probe_repr), dim=1)))
                state = self.probe_norm(state + p_gate * probe_repr)

            downstream = self.downstream_projection(batch["downstream"])
            context, _ = self.downstream_attention(
                state.unsqueeze(1),
                downstream,
                downstream,
                key_padding_mask=~batch["downstream_mask"],
                need_weights=False,
            )
            context = context.squeeze(1)
            gate = torch.sigmoid(self.context_gate(torch.cat((state, context), dim=1)))
            semantic = self.trunk(self.context_norm(state + gate * context))
            actions = self.action_projection(self.action_embedding(batch["actions"]).flatten(1))
            budget = self.budget_projection(batch["budget"])

            joint_hidden = self.joint(torch.cat((semantic, actions, budget), dim=1))
            cf_hidden = self.cf_trunk(torch.cat((semantic, actions), dim=1))

            return {
                "logits": self.policy_head(joint_hidden).squeeze(1),
                "value": self.value_head(joint_hidden).squeeze(1),
                "q_skip_logits": self.q_skip_head(cf_hidden).squeeze(1),
                "q_verify_logits": self.q_verify_head(cf_hidden).squeeze(1),
                "helpful_logits": self.helpful_head(cf_hidden).squeeze(1),
                "harmful_logits": self.harmful_head(cf_hidden).squeeze(1),
                "log_cost": self.cost_head(cf_hidden).squeeze(1),
            }

    return ECPFullTreePolicy


@dataclass
class ECPPolicyCheckpoint:
    state_dict: dict[str, Any]
    embedding_dim: int
    metadata_dim: int
    probe_dim: int
    params: dict[str, Any]
    reference_budget: float
    metadata_mean: np.ndarray
    metadata_scale: np.ndarray
    probe_mean: np.ndarray
    probe_scale: np.ndarray
    algorithm: str
    variant: str
    use_probes: bool
    cp3_only: bool
    seed: int
    fold: int
    history: tuple[dict[str, Any], ...]
    lagrange_multipliers: dict[str, float]
    shadow_calibrations: dict[str, dict[str, float]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _torch().save({"schema_version": "darc-fulltree-ecp-v1", **self.__dict__}, path)

    @classmethod
    def load(cls, path: Path) -> ECPPolicyCheckpoint:
        payload = _torch().load(path, map_location="cpu", weights_only=False)
        if payload.pop("schema_version") != "darc-fulltree-ecp-v1":
            raise ValueError(f"Unsupported ECP checkpoint: {path}")
        for name in ("metadata_mean", "metadata_scale", "probe_mean", "probe_scale"):
            payload[name] = np.asarray(payload[name], dtype=np.float32)
        payload["history"] = tuple(payload.get("history", ()))
        return cls(**payload)

    def instantiate(self, device_name: str) -> tuple[Any, Any]:
        device = select_device(device_name)
        network = ecp_network_class()(
            self.embedding_dim,
            self.metadata_dim,
            self.probe_dim,
            self.params,
            use_probes=self.use_probes,
        ).to(device)
        network.load_state_dict(self.state_dict)
        network.eval()
        return network, device


def ecp_base_arrays(
    encoded: EncodedDARC,
    states: list[MultiHistoryState],
    probes: np.ndarray,
    metadata_mean: np.ndarray,
    metadata_scale: np.ndarray,
    probe_mean: np.ndarray,
    probe_scale: np.ndarray,
    *,
    device: Any | None = None,
) -> dict[str, Any]:
    arrays = base_arrays(encoded, states, metadata_mean, metadata_scale)
    scaled_probes = ((probes - probe_mean) / probe_scale).astype(np.float32)
    arrays["probes"] = np.clip(scaled_probes, -10.0, 10.0)
    if device is None:
        return arrays
    torch = _torch()
    gpu_arrays: dict[str, Any] = {}
    for key, value in arrays.items():
        dtype = (
            torch.bool
            if value.dtype == bool
            else torch.long
            if value.dtype.kind in "iu"
            else torch.float32
        )
        gpu_arrays[key] = torch.as_tensor(value, dtype=dtype, device=device)
    return gpu_arrays


def ecp_policy_batch(
    arrays: dict[str, Any],
    state_indices: np.ndarray,
    allowance: np.ndarray,
    *,
    reference_budget: float,
    device: Any,
) -> dict[str, Any]:
    torch = _torch()
    sample = next(iter(arrays.values()))
    if isinstance(sample, torch.Tensor):
        idx_t = torch.as_tensor(state_indices, dtype=torch.long, device=device)
        allow_t = torch.as_tensor(allowance, dtype=torch.float32, device=device)
        ref = max(float(reference_budget), 1.0)
        pos_allow = allow_t.clamp(min=0.0)
        batch = {key: tensor[idx_t] for key, tensor in arrays.items()}
        batch["budget"] = torch.stack(
            (
                allow_t / ref,
                torch.log1p(pos_allow) / math.log1p(ref),
                (pos_allow / ref).clamp(max=2.0),
            ),
            dim=1,
        )
        return batch
    batch = policy_batch(
        arrays,
        state_indices,
        allowance,
        reference_budget=reference_budget,
        device=device,
    )
    batch["probes"] = torch.as_tensor(arrays["probes"][state_indices], device=device)
    return batch
