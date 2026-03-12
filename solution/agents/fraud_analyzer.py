"""Agent 3 -- FraudAnalyzerAgent

LLM-based fraud classification with token optimization.

Three tiers:
    rule_score >= CONFIDENT_FRAUD_THRESHOLD  ->  label=1, no LLM
    rule_score <= CONFIDENT_SAFE_THRESHOLD   ->  label=0, no LLM
    ambiguous range                          ->  batched LLM call(s)
"""
from __future__ import annotations
import json
import re
from dataclasses import dataclass

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config
from agents.feature_engineer import TransactionFeatures
from agents.data_loader import DataBundle


@dataclass
class Prediction:
    """Final classification for one transaction."""
    transaction_id: str
    label: int       # 0 = legitimate, 1 = fraud
    source: str      # "rule_high" | "rule_low" | "llm" | "rule_fallback"


SYSTEM_PROMPT = """Fraud classifier. For each transaction: 1=FRAUD, 0=LEGIT.
Fraud signals: impossible travel, amount anomaly, late hour, phishing precursor, first-time recipient.
Be conservative: only flag 1 if signals are strong. False positives have real cost.
Reply with ONLY JSON: {"TXN_ID": 0_or_1, ...}"""


class FraudAnalyzerAgent:
    """Classifies transactions as fraud or legitimate, minimizing LLM usage."""

    def __init__(self, session_id: str = "", langfuse_handler=None) -> None:
        self._llm: ChatOpenAI | None = None
        self.session_id = session_id
        self.langfuse_handler = langfuse_handler

    @property
    def llm(self) -> ChatOpenAI:
        if self._llm is None:
            self._llm = ChatOpenAI(
                api_key=config.OPENROUTER_API_KEY,
                base_url=config.BASE_URL,
                model=config.MODEL_ID,
                temperature=config.TEMPERATURE,
                max_tokens=config.MAX_TOKENS,
            )
        return self._llm

    def run(
        self,
        features: dict[str, TransactionFeatures],
        bundle: DataBundle,
    ) -> dict[str, Prediction]:
        self.bundle = bundle
        confident, ambiguous = self._split_by_confidence(features)
        predictions: dict[str, Prediction] = dict(confident)

        if ambiguous:
            llm_predictions = self._classify_with_llm(ambiguous)
            predictions.update(llm_predictions)

        return predictions

    def _split_by_confidence(
        self, features: dict[str, TransactionFeatures]
    ) -> tuple[dict[str, Prediction], dict[str, TransactionFeatures]]:
        confident: dict[str, Prediction] = {}
        ambiguous: dict[str, TransactionFeatures] = {}

        for tid, f in features.items():
            if f.rule_risk_score >= config.CONFIDENT_FRAUD_THRESHOLD:
                confident[tid] = Prediction(transaction_id=tid, label=1, source="rule_high")
            elif f.rule_risk_score <= config.CONFIDENT_SAFE_THRESHOLD:
                confident[tid] = Prediction(transaction_id=tid, label=0, source="rule_low")
            else:
                ambiguous[tid] = f

        return confident, ambiguous

    def _classify_with_llm(
        self, ambiguous: dict[str, TransactionFeatures]
    ) -> dict[str, Prediction]:
        items = list(ambiguous.items())
        all_predictions: dict[str, Prediction] = {}

        for i in range(0, len(items), config.LLM_BATCH_SIZE):
            batch = dict(items[i : i + config.LLM_BATCH_SIZE])
            print(f"  [FraudAnalyzer] LLM batch {i // config.LLM_BATCH_SIZE + 1}: {len(batch)} transactions")
            batch_preds = self._call_llm_batch(batch)
            all_predictions.update(batch_preds)

        return all_predictions

    def _call_llm_batch(
        self, batch: dict[str, TransactionFeatures]
    ) -> dict[str, Prediction]:
        prompt = self._build_minimal_prompt(batch)
        callbacks = [self.langfuse_handler] if self.langfuse_handler else []

        try:
            # Per challenge tutorial: create CallbackHandler inside the LLM call,
            # after update_current_trace sets the session_id on the active trace.
            from utils.langfuse_tracker import get_callback_handler
            handler = get_callback_handler(self.session_id)
            callbacks = [handler] if handler else []

            response = self.llm.invoke(
                [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)],
                config={"callbacks": callbacks},
            )
            return self._parse_response(response.content, batch)
        except Exception as e:
            print(f"  [FraudAnalyzer] LLM call failed: {e} -- falling back to rules")
            return self._fallback_predictions(batch)

    def _build_minimal_prompt(self, batch: dict[str, TransactionFeatures]) -> str:
        lines = []
        for tid, f in batch.items():
            # Compact format: id score sig1=v sig2=v [user:job salary city] [phish:subject]
            sig_str = " ".join(f"{k[:6]}={v:.0f}" for k, v in f.signals.items() if v > 0)
            line = f"{tid} s={f.rule_risk_score:.0f} {f.feature_summary.split(' ', 1)[-1]} {sig_str}"

            if f.sender_user:
                u = f.sender_user
                line += f" u={u.job[:8]},{u.salary//1000}k,{u.city[:6]}"

                emails = self.bundle.emails.get(u.full_name, [])
                for mail in emails:
                    lower = mail.lower()
                    if any(kw in lower for kw in ["urgent", "verify", "suspend", "unauthorized"]):
                        subj = re.search(r'Subject:\s*(.+)', mail)
                        if subj:
                            line += f" phish={subj.group(1).strip()[:40]!r}"
                        break

            lines.append(line)

        lines.append(f"\nJSON:")
        return "\n".join(lines)

    def _parse_response(
        self, response: str, batch: dict[str, TransactionFeatures]
    ) -> dict[str, Prediction]:
        try:
            clean = response.strip()
            if clean.startswith("```"):
                clean = clean.split("```")[1]
                if clean.startswith("json"):
                    clean = clean[4:]
            labels: dict[str, int] = json.loads(clean.strip())
        except (json.JSONDecodeError, IndexError):
            print(f"  [FraudAnalyzer] Failed to parse LLM response -- using fallback")
            return self._fallback_predictions(batch)

        predictions: dict[str, Prediction] = {}
        for tid, f in batch.items():
            label = labels.get(tid)
            if label is None:
                label = 1 if f.rule_risk_score > config.FALLBACK_THRESHOLD else 0
                predictions[tid] = Prediction(transaction_id=tid, label=int(label), source="rule_fallback")
            else:
                predictions[tid] = Prediction(transaction_id=tid, label=int(label), source="llm")
        return predictions

    def _fallback_predictions(self, batch: dict[str, TransactionFeatures]) -> dict[str, Prediction]:
        return {
            tid: Prediction(
                transaction_id=tid,
                label=1 if f.rule_risk_score > config.FALLBACK_THRESHOLD else 0,
                source="rule_fallback",
            )
            for tid, f in batch.items()
        }
