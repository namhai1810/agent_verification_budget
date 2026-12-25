"""Paper-adapted selective-verification baselines.

These are protocol adaptations, not claims of exact reproduction of the named
papers.  Every estimator is fitted on outer-training tasks only.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler, normalize

LABELS = (-1, 0, 1)


@dataclass(frozen=True)
class ActionEstimate:
    helpful: float
    harmful: float
    no_change: float
    predicted_tokens: float
    predicted_latency: float
    uncertainty: float
    score: float


class PaperPolicyModel:
    def __init__(
        self,
        method: str,
        params: dict[str, Any],
        *,
        seed: int,
        voi_variant: str = "",
    ) -> None:
        self.method = method
        self.params = dict(params)
        self.seed = int(seed)
        self.voi_variant = voi_variant
        self.feature_scaler: StandardScaler | None = None
        self.pca: PCA | None = None
        self.classifier: LogisticRegression | None = None
        self.class_prior: dict[int, float] | None = None
        self.helpful_classifier: LogisticRegression | None = None
        self.harmful_classifier: LogisticRegression | None = None
        self.cost_model: Ridge | None = None
        self.latency_model: Ridge | None = None
        self.train_features: np.ndarray | None = None
        self.train_skip: np.ndarray | None = None
        self.train_verify: np.ndarray | None = None
        self.train_cost: np.ndarray | None = None
        self.train_latency: np.ndarray | None = None
        self.reference_cost = 1.0
        self._constant_helpful: float | None = None
        self._constant_harmful: float | None = None

    def _base_fit_transform(self, structured: np.ndarray, semantic: np.ndarray) -> np.ndarray:
        if self.method == "sevra_lr":
            values = structured
        elif self.method in {"latentgate", "voi"}:
            dimension = min(
                int(self.params.get("pca_dimension", 64)),
                max(1, semantic.shape[0] - 1),
                semantic.shape[1],
            )
            self.pca = PCA(
                n_components=dimension,
                whiten=True,
                svd_solver="randomized",
                random_state=self.seed,
            )
            reduced = self.pca.fit_transform(semantic)
            values = reduced if self.method == "latentgate" else np.column_stack((reduced, structured))
        elif self.method == "evoroute_ts":
            values = normalize(semantic, norm="l2")
        else:
            raise ValueError(self.method)
        if self.method == "evoroute_ts":
            return np.asarray(values, dtype=np.float32)
        self.feature_scaler = StandardScaler()
        return self.feature_scaler.fit_transform(values).astype(np.float32)

    def _base_transform(self, structured: np.ndarray, semantic: np.ndarray) -> np.ndarray:
        if self.method == "sevra_lr":
            values = structured
        elif self.method in {"latentgate", "voi"}:
            if self.pca is None:
                raise RuntimeError("PCA is not fitted")
            reduced = self.pca.transform(semantic)
            values = reduced if self.method == "latentgate" else np.column_stack((reduced, structured))
        elif self.method == "evoroute_ts":
            return np.asarray(normalize(semantic, norm="l2"), dtype=np.float32)
        else:
            raise ValueError(self.method)
        if self.feature_scaler is None:
            raise RuntimeError("Feature scaler is not fitted")
        return self.feature_scaler.transform(values).astype(np.float32)

    @staticmethod
    def _binary_fit(
        features: np.ndarray, target: np.ndarray, *, c_value: float, seed: int
    ) -> tuple[LogisticRegression | None, float | None]:
        if len(np.unique(target)) < 2:
            return None, float(np.mean(target))
        model = LogisticRegression(
            C=c_value,
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
        )
        model.fit(features, target)
        return model, None

    def fit(
        self,
        structured: np.ndarray,
        semantic: np.ndarray,
        labels: np.ndarray,
        skip_outcomes: np.ndarray,
        verify_outcomes: np.ndarray,
        costs: np.ndarray,
        latency: np.ndarray,
    ) -> PaperPolicyModel:
        features = self._base_fit_transform(structured, semantic)
        self.reference_cost = max(float(np.median(costs)), 1.0)
        if self.method in {"sevra_lr", "latentgate"}:
            class_weight = self.params.get("class_weight")
            unique, counts = np.unique(labels, return_counts=True)
            self.class_prior = {
                int(label): float(count / counts.sum()) for label, count in zip(unique, counts, strict=True)
            }
            if len(unique) >= 2:
                self.classifier = LogisticRegression(
                    C=float(self.params.get("c", 1.0)),
                    max_iter=2500,
                    class_weight="balanced" if class_weight == "balanced" else None,
                    random_state=self.seed,
                )
                self.classifier.fit(features, labels)
        elif self.method == "voi":
            c_value = float(self.params.get("c", 1.0))
            self.helpful_classifier, self._constant_helpful = self._binary_fit(
                features, (labels == 1).astype(int), c_value=c_value, seed=self.seed
            )
            self.harmful_classifier, self._constant_harmful = self._binary_fit(
                features, (labels == -1).astype(int), c_value=c_value, seed=self.seed + 1
            )
        else:
            self.train_features = features
            self.train_skip = np.asarray(skip_outcomes, dtype=np.float32)
            self.train_verify = np.asarray(verify_outcomes, dtype=np.float32)
            self.train_cost = np.asarray(costs, dtype=np.float32)
            self.train_latency = np.asarray(latency, dtype=np.float32)
        if self.method != "evoroute_ts":
            self.cost_model = Ridge(alpha=1.0).fit(features, np.log1p(np.maximum(costs, 0.0)))
            self.latency_model = Ridge(alpha=1.0).fit(features, np.log1p(np.maximum(latency, 0.0)))
        return self

    def _multiclass(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.classifier is None:
            if self.class_prior is None:
                raise RuntimeError("Classifier is not fitted")
            return (
                np.full(len(features), self.class_prior.get(1, 0.0)),
                np.full(len(features), self.class_prior.get(-1, 0.0)),
                np.full(len(features), self.class_prior.get(0, 0.0)),
            )
        raw = self.classifier.predict_proba(features)
        table = {int(label): raw[:, index] for index, label in enumerate(self.classifier.classes_)}
        zeros = np.zeros(len(features), dtype=float)
        return table.get(1, zeros), table.get(-1, zeros), table.get(0, zeros)

    @staticmethod
    def _binary_probability(
        model: LogisticRegression | None, constant: float | None, features: np.ndarray
    ) -> np.ndarray:
        if model is None:
            return np.full(len(features), float(constant or 0.0))
        return model.predict_proba(features)[:, 1]

    def predict(
        self,
        structured: np.ndarray,
        semantic: np.ndarray,
        *,
        remaining_fraction: float,
        rng: np.random.Generator,
        stochastic: bool,
    ) -> list[ActionEstimate]:
        features = self._base_transform(structured, semantic)
        if self.method == "evoroute_ts":
            return self._retrieve(features, remaining_fraction, rng, stochastic)
        if self.method in {"sevra_lr", "latentgate"}:
            helpful, harmful, no_change = self._multiclass(features)
        else:
            helpful = self._binary_probability(self.helpful_classifier, self._constant_helpful, features)
            harmful = self._binary_probability(self.harmful_classifier, self._constant_harmful, features)
            overlap = np.minimum(helpful, harmful)
            helpful = helpful - overlap
            harmful = harmful - overlap
            no_change = np.maximum(1.0 - helpful - harmful, 0.0)
        if self.cost_model is None or self.latency_model is None:
            raise RuntimeError("Cost/latency models are not fitted")
        cost = np.maximum(np.expm1(self.cost_model.predict(features)), 0.0)
        latency = np.maximum(np.expm1(self.latency_model.predict(features)), 0.0)
        uncertainty = np.sqrt(helpful * (1.0 - helpful) + harmful * (1.0 - harmful))
        output = []
        for index in range(len(features)):
            score = self._utility(
                float(helpful[index]),
                float(harmful[index]),
                float(cost[index]),
                float(uncertainty[index]),
                remaining_fraction,
            )
            output.append(
                ActionEstimate(
                    float(helpful[index]),
                    float(harmful[index]),
                    float(no_change[index]),
                    float(cost[index]),
                    float(latency[index]),
                    float(uncertainty[index]),
                    score,
                )
            )
        return output

    def _utility(
        self,
        helpful: float,
        harmful: float,
        cost: float,
        uncertainty: float,
        remaining_fraction: float,
    ) -> float:
        normalized_cost = cost / self.reference_cost
        pressure = max(0.0, 1.0 - remaining_fraction)
        if self.method == "voi":
            risk = float(self.params.get("risk_weight", 1.0))
            uncertainty_weight = float(self.params.get("uncertainty_weight", 0.25))
            if self.voi_variant == "cost_normalized":
                return (helpful - risk * harmful) / max(1.0 + normalized_cost, 1e-6)
            return helpful - risk * harmful - uncertainty_weight * uncertainty - pressure * normalized_cost
        return helpful - harmful - pressure * normalized_cost

    def _retrieve(
        self,
        features: np.ndarray,
        remaining_fraction: float,
        rng: np.random.Generator,
        stochastic: bool,
    ) -> list[ActionEstimate]:
        if any(
            value is None
            for value in (
                self.train_features,
                self.train_skip,
                self.train_verify,
                self.train_cost,
                self.train_latency,
            )
        ):
            raise RuntimeError("Experience store is not fitted")
        output = []
        k = min(int(self.params.get("neighbors", 16)), len(self.train_features))
        temperature = max(float(self.params.get("distance_temperature", 0.2)), 1e-4)
        for query in features:
            similarity = self.train_features @ query
            chosen = np.argpartition(similarity, -k)[-k:]
            weight = np.exp((similarity[chosen] - similarity[chosen].max()) / temperature)
            weight /= max(float(weight.sum()), 1e-12)
            skip_success = float(np.dot(weight, self.train_skip[chosen]))
            verify_success = float(np.dot(weight, self.train_verify[chosen]))
            effective_n = max(float(1.0 / np.square(weight).sum()), 1.0)
            alpha_v = 1.0 + verify_success * effective_n
            beta_v = 1.0 + (1.0 - verify_success) * effective_n
            alpha_s = 1.0 + skip_success * effective_n
            beta_s = 1.0 + (1.0 - skip_success) * effective_n
            sampled_v = float(rng.beta(alpha_v, beta_v)) if stochastic else verify_success
            sampled_s = float(rng.beta(alpha_s, beta_s)) if stochastic else skip_success
            helpful = float(np.dot(weight, (self.train_verify[chosen] > self.train_skip[chosen])))
            harmful = float(np.dot(weight, (self.train_verify[chosen] < self.train_skip[chosen])))
            no_change = max(0.0, 1.0 - helpful - harmful)
            cost = float(np.dot(weight, self.train_cost[chosen]))
            latency = float(np.dot(weight, self.train_latency[chosen]))
            uncertainty = float(
                np.sqrt(
                    verify_success * (1 - verify_success) / (effective_n + 2.0)
                    + skip_success * (1 - skip_success) / (effective_n + 2.0)
                )
            )
            # Pareto filter: positive-cost Verify cannot dominate when its estimated
            # success is no better than Skip.
            score = sampled_v - sampled_s
            if verify_success <= skip_success and cost > 0:
                score = min(score, -1e-9)
            score -= max(0.0, 1.0 - remaining_fraction) * cost / self.reference_cost
            output.append(ActionEstimate(helpful, harmful, no_change, cost, latency, uncertainty, score))
        return output


def candidate_grid(method: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    values = config["methods"][method]
    if method == "sevra_lr":
        return [
            {"c": c_value, "class_weight": weight}
            for c_value, weight in itertools.product(values["c_grid"], values["class_weight_grid"])
        ]
    if method == "latentgate":
        return [
            {"pca_dimension": dimension, "c": c_value, "class_weight": "balanced"}
            for dimension, c_value in itertools.product(values["pca_dimensions"], values["c_grid"])
        ]
    if method == "evoroute_ts":
        return [
            {
                "neighbors": neighbors,
                "distance_temperature": values["distance_temperature"],
            }
            for neighbors in values["neighbors_grid"]
        ]
    if method == "voi":
        return [
            {
                "pca_dimension": dimension,
                "c": c_value,
                "risk_weight": risk,
                "uncertainty_weight": values["uncertainty_weight"],
            }
            for dimension, c_value, risk in itertools.product(
                values["pca_dimensions"], values["c_grid"], values["risk_weight_grid"]
            )
        ]
    raise ValueError(method)


def helpful_auprc(labels: np.ndarray, estimates: list[ActionEstimate]) -> float:
    target = (labels == 1).astype(int)
    if len(np.unique(target)) < 2:
        return 0.0
    return float(average_precision_score(target, [row.helpful for row in estimates]))
