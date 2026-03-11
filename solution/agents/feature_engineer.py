"""Agent 2 — FeatureEngineerAgent

Computes per-entity quantitative risk features and a rule-based fraud score.

Token optimization: the rule_risk_score (0–100) determines whether an entity
needs LLM analysis at all. Most entities should be classified by rules alone.

TODO tomorrow:
- Add computed fields to EntityFeatures based on dataset signals
- Implement _compute_risk_score() with weighted fraud indicators
- Typical signals: transaction frequency, amount anomalies, merchant patterns,
  time-of-day patterns, geographic anomalies — adapt to actual dataset
"""
from __future__ import annotations
from dataclasses import dataclass, field
from .data_loader import DataBundle, TransactionRecord


@dataclass
class EntityFeatures:
    """Computed risk features for a single entity (account/card/user).

    TODO: add fields as signals are identified from the dataset.
    """
    entity_id: str
    rule_risk_score: float = 0.0    # composite score 0–100
    rule_prediction: int = 0        # 0=legitimate, 1=fraud (rule-based)
    total_transactions: int = 0
    # TODO: add computed features (means, stdevs, slopes, counts, etc.)
    feature_summary: str = ""       # compact text used in LLM prompt


class FeatureEngineerAgent:
    """Computes rule-based risk features for all entities. No LLM calls."""

    def run(self, bundle: DataBundle) -> dict[str, EntityFeatures]:
        """Compute EntityFeatures for every entity in the bundle.

        Returns:
            dict mapping entity_id → EntityFeatures
        """
        # TODO: implement
        # features = {}
        # entity_txns = self._group_by_entity(bundle.transactions)
        # for entity_id, txns in entity_txns.items():
        #     features[entity_id] = self._compute_features(entity_id, txns)
        # return features
        raise NotImplementedError("FeatureEngineerAgent.run() — implement after inspecting dataset")

    def _group_by_entity(
        self, transactions: list[TransactionRecord]
    ) -> dict[str, list[TransactionRecord]]:
        """Group transactions by entity_id."""
        groups: dict[str, list[TransactionRecord]] = {}
        for txn in transactions:
            groups.setdefault(txn.entity_id, []).append(txn)
        return groups

    def _compute_features(
        self, entity_id: str, transactions: list[TransactionRecord]
    ) -> EntityFeatures:
        """Compute all features and risk score for one entity.

        TODO: implement risk score formula using weighted fraud signals.
        Risk score formula structure (adapt weights to dataset):
            score += escalation_signal_points   # strongest signal (up to 40pts)
            score += anomaly_points             # statistical anomalies (up to 30pts)
            score += pattern_points             # behavioral patterns (up to 30pts)
            score = min(100, max(0, score))
        """
        raise NotImplementedError

    def _compute_risk_score(self, entity_id: str, transactions: list[TransactionRecord]) -> float:
        """Return a composite fraud risk score between 0 and 100.

        TODO: implement with actual fraud signals from the dataset.
        """
        raise NotImplementedError

    def summarize(self, features: dict[str, EntityFeatures]) -> str:
        """Return a compact multi-line summary of all entities for debugging."""
        lines = []
        for eid, f in features.items():
            lines.append(f"[{eid}] score={f.rule_risk_score:.1f} pred={f.rule_prediction} txns={f.total_transactions}")
        return "\n".join(lines)
