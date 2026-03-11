"""Agent 3 — FraudAnalyzerAgent

LLM-based fraud classification with token optimization.

Token optimization strategy:
    rule_score >= CONFIDENT_FRAUD_THRESHOLD  →  label=1, no LLM
    rule_score <= CONFIDENT_SAFE_THRESHOLD   →  label=0, no LLM
    20 < score < 65                          →  single batched LLM call

Only entities in the ambiguous range are sent to the LLM, in one batch.
LLM is lazily initialized — if all entities are confident, 0 tokens are used.

TODO tomorrow:
- Write SYSTEM_PROMPT based on actual fraud signals from dataset
- Implement _build_minimal_prompt() with compact feature representation
- Implement _parse_response() to extract JSON labels from LLM output
"""
from __future__ import annotations
import json
from dataclasses import dataclass

from langchain_openai import ChatOpenAI

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config
from agents.feature_engineer import EntityFeatures


@dataclass
class Prediction:
    """Final classification for one entity."""
    entity_id: str
    label: int      # 0 = legitimate, 1 = fraud
    source: str     # "rule_high" | "rule_low" | "llm" | "rule_fallback"


# TODO: rewrite this prompt based on actual fraud signals from dataset
SYSTEM_PROMPT = """You are a fraud detection classifier.

Given a list of entities with their risk features, classify each as:
- 1 (FRAUD): entity shows strong fraud indicators
- 0 (LEGITIMATE): entity appears to be normal behavior

Respond with ONLY a JSON object: {"ENTITY_ID": 0_or_1, ...}

TODO: add specific fraud classification rules based on dataset signals.
"""


class FraudAnalyzerAgent:
    """Classifies entities as fraud (1) or legitimate (0), minimizing LLM usage."""

    def __init__(self, langfuse_handler=None) -> None:
        self._llm: ChatOpenAI | None = None
        self.langfuse_handler = langfuse_handler

    @property
    def llm(self) -> ChatOpenAI:
        """Lazily initialize LLM — only created if ambiguous cases exist."""
        if self._llm is None:
            self._llm = ChatOpenAI(
                api_key=config.OPENROUTER_API_KEY,
                base_url=config.BASE_URL,
                model=config.MODEL_ID,
                temperature=config.TEMPERATURE,
                max_tokens=config.MAX_TOKENS,
            )
        return self._llm

    def run(self, features: dict[str, EntityFeatures]) -> dict[str, Prediction]:
        """Classify all entities. Uses LLM only for ambiguous cases.

        Returns:
            dict mapping entity_id → Prediction
        """
        confident, ambiguous = self._split_by_confidence(features)
        predictions: dict[str, Prediction] = dict(confident)

        if ambiguous:
            llm_predictions = self._classify_with_llm(ambiguous)
            predictions.update(llm_predictions)

        return predictions

    def _split_by_confidence(
        self, features: dict[str, EntityFeatures]
    ) -> tuple[dict[str, Prediction], dict[str, EntityFeatures]]:
        """Split entities into confident predictions and ambiguous cases.

        Returns:
            (confident_predictions, ambiguous_features)
        """
        confident: dict[str, Prediction] = {}
        ambiguous: dict[str, EntityFeatures] = {}

        for entity_id, f in features.items():
            if f.rule_risk_score >= config.CONFIDENT_FRAUD_THRESHOLD:
                confident[entity_id] = Prediction(entity_id=entity_id, label=1, source="rule_high")
            elif f.rule_risk_score <= config.CONFIDENT_SAFE_THRESHOLD:
                confident[entity_id] = Prediction(entity_id=entity_id, label=0, source="rule_low")
            else:
                ambiguous[entity_id] = f

        return confident, ambiguous

    def _classify_with_llm(
        self, ambiguous: dict[str, EntityFeatures]
    ) -> dict[str, Prediction]:
        """Make a single batched LLM call for all ambiguous entities.

        Returns:
            dict mapping entity_id → Prediction (source="llm")
        """
        prompt = self._build_minimal_prompt(ambiguous)
        callbacks = [self.langfuse_handler] if self.langfuse_handler else []

        try:
            from langchain_core.messages import SystemMessage, HumanMessage
            response = self.llm.invoke(
                [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)],
                config={"callbacks": callbacks},
            )
            return self._parse_response(response.content, ambiguous)
        except Exception as e:
            print(f"[FraudAnalyzer] LLM call failed: {e} — falling back to rule predictions")
            return {
                eid: Prediction(entity_id=eid, label=f.rule_prediction, source="rule_fallback")
                for eid, f in ambiguous.items()
            }

    def _build_minimal_prompt(self, ambiguous: dict[str, EntityFeatures]) -> str:
        """Build a compact prompt containing only ambiguous entities.

        TODO: adapt format to include the 2-3 strongest signals from the dataset.
        Example compact line format:
            [ENTITY_ID] txns=N score=S <signal1>=V <signal2>=V
        """
        # TODO: implement compact prompt using EntityFeatures fields
        lines = []
        for eid, f in ambiguous.items():
            lines.append(f"[{eid}] score={f.rule_risk_score:.1f} {f.feature_summary}")
        entities_to_classify = list(ambiguous.keys())
        lines.append(f"\nClassify {entities_to_classify} → JSON only")
        return "\n".join(lines)

    def _parse_response(
        self, response: str, ambiguous: dict[str, EntityFeatures]
    ) -> dict[str, Prediction]:
        """Parse LLM JSON response into Prediction objects.

        Falls back to rule predictions for any entity not found in response.
        """
        # TODO: make parsing robust to LLM wrapping JSON in markdown code blocks
        try:
            # Strip markdown code fences if present
            clean = response.strip()
            if clean.startswith("```"):
                clean = clean.split("```")[1]
                if clean.startswith("json"):
                    clean = clean[4:]
            labels: dict[str, int] = json.loads(clean.strip())
        except (json.JSONDecodeError, IndexError):
            print(f"[FraudAnalyzer] Failed to parse LLM response — using rule fallback")
            return {
                eid: Prediction(entity_id=eid, label=f.rule_prediction, source="rule_fallback")
                for eid, f in ambiguous.items()
            }

        predictions: dict[str, Prediction] = {}
        for eid, f in ambiguous.items():
            label = labels.get(eid, f.rule_prediction)
            predictions[eid] = Prediction(entity_id=eid, label=int(label), source="llm")
        return predictions
