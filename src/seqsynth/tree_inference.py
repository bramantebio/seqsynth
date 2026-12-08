"""Pure-Python JSON gradient-boosted tree evaluator with exact TreePath attributions.

Evaluates binary logistic XGBoost ensembles exported to compact JSON without
requiring ``xgboost`` or ``shap`` at runtime. Matches native XGBoost
``predict_proba`` to float32 precision (< 1e-6) while computing exact additive
Saabas / TreePath log-odds feature contributions along each tree's root-to-leaf
path.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True, slots=True)
class _CompiledNode:
    """Internal compact representation of one tree node."""

    is_leaf: bool
    feature_idx: int
    threshold_f32: np.float32
    yes_idx: int
    no_idx: int
    missing_idx: int
    value: float


def _compile_tree(raw_nodes: Sequence[Mapping[str, Any]]) -> tuple[_CompiledNode, ...]:
    compiled: list[_CompiledNode] = []
    for node in raw_nodes:
        if "l" in node:
            leaf_val = float(node["l"])
            compiled.append(
                _CompiledNode(
                    is_leaf=True,
                    feature_idx=-1,
                    threshold_f32=np.float32(0.0),
                    yes_idx=-1,
                    no_idx=-1,
                    missing_idx=-1,
                    value=leaf_val,
                )
            )
        else:
            compiled.append(
                _CompiledNode(
                    is_leaf=False,
                    feature_idx=int(node["f"]),
                    threshold_f32=np.float32(float(node["t"])),
                    yes_idx=int(node["y"]),
                    no_idx=int(node["n"]),
                    missing_idx=int(node["m"]),
                    value=float(node["v"]),
                )
            )
    return tuple(compiled)


def _flatten_xgb_tree(
    xgb_node: Mapping[str, Any],
    name_to_idx: Mapping[str, int],
) -> list[dict[str, float | int]]:
    """Flatten a recursive XGBoost JSON dump tree into a compact 0-indexed node array.

    Computes cover-weighted expected leaf values ``v`` for every internal node so
    Saabas / TreePath attributions can be evaluated in O(depth) at inference time.
    """
    nodes: list[dict[str, float | int]] = []

    def _visit(node: Mapping[str, Any]) -> tuple[int, float, float]:
        """Return ``(compact_node_idx, expected_value, total_cover)``."""
        idx = len(nodes)
        cover = float(node.get("cover", 1.0))

        if "leaf" in node:
            leaf_val = float(node["leaf"])
            nodes.append({"l": leaf_val})
            return idx, leaf_val, cover

        # Reserve slot for this internal node before visiting children
        nodes.append({})

        split_key = str(node["split"])
        if split_key in name_to_idx:
            feat_idx = name_to_idx[split_key]
        elif split_key.startswith("f") and split_key[1:].isdigit():
            feat_idx = int(split_key[1:])
        else:
            raise ValueError(f"Unknown split feature '{split_key}' in XGBoost tree dump")

        children = node["children"]
        child_by_id: dict[int, Mapping[str, Any]] = {int(ch["nodeid"]): ch for ch in children}
        yes_orig = int(node["yes"])
        no_orig = int(node["no"])
        missing_orig = int(node["missing"])

        yes_idx, yes_val, yes_cov = _visit(child_by_id[yes_orig])
        no_idx, no_val, no_cov = _visit(child_by_id[no_orig])
        if missing_orig == yes_orig:
            missing_idx = yes_idx
        elif missing_orig == no_orig:
            missing_idx = no_idx
        else:
            raise ValueError(f"Unexpected missing branch id {missing_orig} (expected {yes_orig} or {no_orig})")

        total_cov = yes_cov + no_cov
        expected_val = (
            (yes_cov * yes_val + no_cov * no_val) / total_cov if total_cov > 0.0 else 0.5 * (yes_val + no_val)
        )

        nodes[idx] = {
            "f": feat_idx,
            "t": float(np.float32(float(node["split_condition"]))),
            "y": yes_idx,
            "n": no_idx,
            "m": missing_idx,
            "v": round(expected_val, 8),
        }
        return idx, expected_val, (cover if cover > 0.0 else total_cov)

    _visit(xgb_node)
    return nodes


class TreeEnsembleModel:
    """Pure-Python binary logistic gradient-boosted tree ensemble."""

    def __init__(
        self,
        *,
        version: str,
        feature_names: Sequence[str],
        base_score: float,
        trees: Sequence[Sequence[Mapping[str, Any]]],
        metrics: Mapping[str, Any] | None = None,
    ) -> None:
        if not feature_names:
            raise ValueError("feature_names cannot be empty")
        self.version: str = version
        self.feature_names: tuple[str, ...] = tuple(feature_names)
        self.base_score: float = float(base_score)
        self.metrics: dict[str, Any] = dict(metrics) if metrics is not None else {}
        self._raw_trees: list[list[dict[str, float | int]]] = [
            [{k: (int(v) if k in ("f", "y", "n", "m") else float(v)) for k, v in node.items()} for node in tree]
            for tree in trees
        ]
        self._compiled_trees: tuple[tuple[_CompiledNode, ...], ...] = tuple(_compile_tree(t) for t in self._raw_trees)
        self._expected_base_log_odds: float = self.base_score + sum(
            tree[0].value for tree in self._compiled_trees if tree
        )

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @property
    def n_trees(self) -> int:
        return len(self._compiled_trees)

    @property
    def expected_base_log_odds(self) -> float:
        """Expected baseline log-odds across the training distribution (base_score + sum of tree root values)."""
        return self._expected_base_log_odds

    def _to_vector(self, features: Mapping[str, float] | Sequence[float]) -> list[np.float32]:
        if isinstance(features, Mapping):
            vec: list[np.float32] = []
            for name in self.feature_names:
                if name not in features:
                    raise KeyError(f"Missing required model feature '{name}'")
                vec.append(np.float32(features[name]))
            return vec
        if len(features) != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {len(features)}")
        return [np.float32(val) for val in features]

    def predict_with_contributions(
        self,
        features: Mapping[str, float] | Sequence[float],
    ) -> tuple[float, float, float, list[float]]:
        """Predict probability, raw log-odds, expected baseline log-odds, and exact additive contributions.

        Satisfies the exact additive identity:
        ``expected_base_log_odds + sum(contributions) == raw_log_odds``.
        """
        vec = self._to_vector(features)
        contribs = [0.0] * len(self.feature_names)
        margin = self.base_score

        for tree in self._compiled_trees:
            if not tree:
                continue
            node = tree[0]
            while not node.is_leaf:
                x_val = vec[node.feature_idx]
                if math.isnan(float(x_val)):
                    nxt_idx = node.missing_idx
                elif x_val < node.threshold_f32:
                    nxt_idx = node.yes_idx
                else:
                    nxt_idx = node.no_idx
                child = tree[nxt_idx]
                contribs[node.feature_idx] += child.value - node.value
                node = child
            margin += node.value

        return sigmoid(margin), margin, self._expected_base_log_odds, contribs

    def predict_margin(self, features: Mapping[str, float] | Sequence[float]) -> float:
        """Return raw log-odds margin ``base_score + sum(leaf_values)``."""
        _, margin, _, _ = self.predict_with_contributions(features)
        return margin

    def predict_proba(self, features: Mapping[str, float] | Sequence[float]) -> float:
        """Return predicted positive-class probability in ``[0.0, 1.0]``."""
        prob, _, _, _ = self.predict_with_contributions(features)
        return prob

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize model to a compact, human-inspectable JSON-compatible dictionary."""
        return {
            "version": self.version,
            "model_type": "xgboost_binary_logistic",
            "feature_names": list(self.feature_names),
            "base_score": self.base_score,
            "metrics": self.metrics,
            "trees": self._raw_trees,
        }

    def save(self, path: str | Path) -> None:
        """Write compact JSON model to ``path``."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_json_dict(), fh, separators=(",", ":"))

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> TreeEnsembleModel:
        """Deserialize a ``TreeEnsembleModel`` from a parsed JSON dictionary."""
        return cls(
            version=str(data["version"]),
            feature_names=[str(name) for name in data["feature_names"]],
            base_score=float(data["base_score"]),
            trees=data["trees"],
            metrics=data.get("metrics"),
        )

    @classmethod
    def load(cls, path: str | Path) -> TreeEnsembleModel:
        """Load a ``TreeEnsembleModel`` from a JSON file."""
        with Path(path).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_json_dict(data)

    @classmethod
    def from_xgboost(
        cls,
        xgb_model: Any,
        feature_names: Sequence[str],
        *,
        metrics: Mapping[str, Any] | None = None,
        version: str = "0.1.0",
    ) -> TreeEnsembleModel:
        """Export a fitted binary logistic ``XGBClassifier`` or ``xgboost.Booster`` to JSON format."""
        booster = xgb_model.get_booster() if hasattr(xgb_model, "get_booster") else xgb_model
        cfg = json.loads(booster.save_config())
        raw_bs = str(cfg["learner"]["learner_model_param"]["base_score"]).strip("[]")
        bs_prob = float(raw_bs)
        if not (0.0 < bs_prob < 1.0):
            raise ValueError(f"Expected binary logistic base_score probability in (0, 1), got {bs_prob}")
        bs_logit = math.log(bs_prob / (1.0 - bs_prob))

        name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
        dump_trees = [json.loads(tree_str) for tree_str in booster.get_dump(dump_format="json", with_stats=True)]
        compact_trees = [_flatten_xgb_tree(tree, name_to_idx) for tree in dump_trees]
        return cls(
            version=version,
            feature_names=feature_names,
            base_score=bs_logit,
            trees=compact_trees,
            metrics=metrics,
        )
