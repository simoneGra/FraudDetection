"""Agent 2 -- FeatureEngineerAgent

Computes per-transaction risk scores using 5 structural signal categories.
No LLM calls. The rule_risk_score determines whether the transaction needs
LLM analysis (score in ambiguous range 20-65) or can be classified by rules.
"""
from __future__ import annotations
import re
import math
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict

from .data_loader import DataBundle, TransactionRecord, UserProfile, LocationRecord

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


@dataclass
class TransactionFeatures:
    """Computed risk features for a single transaction."""
    transaction_id: str
    rule_risk_score: float = 0.0
    rule_prediction: int = 0
    signals: dict = field(default_factory=dict)
    feature_summary: str = ""
    sender_user: UserProfile | None = None
    recipient_user: UserProfile | None = None


class FeatureEngineerAgent:
    """Computes rule-based risk features for all transactions. No LLM calls."""

    def run(self, bundle: DataBundle) -> dict[str, TransactionFeatures]:
        self.bundle = bundle
        self.user_txn_stats = self._compute_user_stats(bundle)
        self.sender_history = self._build_sender_history(bundle)
        self.sender_recipients = self._build_sender_recipients(bundle)

        features: dict[str, TransactionFeatures] = {}
        for txn in bundle.transactions:
            features[txn.transaction_id] = self._score_transaction(txn)
        return features

    def _score_transaction(self, txn: TransactionRecord) -> TransactionFeatures:
        sender_user = self._resolve_user(txn.sender_id, txn.sender_iban)
        recipient_user = self._resolve_user(txn.recipient_id, txn.recipient_iban)

        signals: dict[str, float] = {}
        signals.update(self._amount_signals(txn, sender_user))
        signals.update(self._temporal_signals(txn))
        signals.update(self._geographic_signals(txn, sender_user))
        signals.update(self._counterparty_signals(txn))
        signals.update(self._phishing_signals(txn, sender_user))

        total = min(100.0, max(0.0, sum(signals.values())))
        prediction = 1 if total >= config.CONFIDENT_FRAUD_THRESHOLD else 0

        sig_parts = [f"{k}={v:.0f}" for k, v in signals.items() if v > 0]
        summary = f"type={txn.transaction_type} amt={txn.amount:.2f} {' '.join(sig_parts)}"

        return TransactionFeatures(
            transaction_id=txn.transaction_id,
            rule_risk_score=total,
            rule_prediction=prediction,
            signals=signals,
            feature_summary=summary,
            sender_user=sender_user,
            recipient_user=recipient_user,
        )

    # -- Signal Category 1: Amount Anomalies (up to 25pts) ----------------

    def _amount_signals(self, txn: TransactionRecord, user: UserProfile | None) -> dict[str, float]:
        signals: dict[str, float] = {}
        if not user:
            return signals

        stats = self.user_txn_stats.get(user.full_name)
        if stats:
            avg = stats["avg_amount"]
            std = stats["std_amount"]
            if std > 0 and avg > 0:
                z = abs(txn.amount - avg) / std
                if z > 3:
                    signals["amount_zscore"] = min(15.0, z * 3)
                elif z > 2:
                    signals["amount_zscore"] = z * 2

        monthly_salary = user.salary / 12
        if monthly_salary > 0:
            ratio = txn.amount / monthly_salary
            if ratio > 1.0:
                signals["salary_ratio"] = min(10.0, ratio * 5)
            elif ratio > 0.5:
                signals["salary_ratio"] = ratio * 4

        return signals

    # -- Signal Category 2: Temporal Anomalies (up to 20pts) ---------------

    def _temporal_signals(self, txn: TransactionRecord) -> dict[str, float]:
        signals: dict[str, float] = {}
        try:
            ts = datetime.fromisoformat(txn.timestamp)
        except (ValueError, TypeError):
            return signals

        if 0 <= ts.hour < 5:
            signals["late_hour"] = 10.0
        elif 5 <= ts.hour < 6:
            signals["late_hour"] = 5.0

        # Rapid burst: multiple txns from same sender within 1 hour
        history = self.sender_history.get(txn.sender_id, [])
        nearby = 0
        for other_ts_str in history:
            if other_ts_str == txn.timestamp:
                continue
            try:
                other_ts = datetime.fromisoformat(other_ts_str)
                if abs((other_ts - ts).total_seconds()) < 3600:
                    nearby += 1
            except (ValueError, TypeError):
                continue

        if nearby >= 3:
            signals["rapid_burst"] = 10.0
        elif nearby >= 2:
            signals["rapid_burst"] = 5.0

        return signals

    # -- Signal Category 3: Geographic Anomalies (up to 25pts) -------------

    def _geographic_signals(self, txn: TransactionRecord, user: UserProfile | None) -> dict[str, float]:
        signals: dict[str, float] = {}
        if not user or not txn.location:
            return signals

        txn_loc = txn.location.strip().lower()
        user_city = user.city.strip().lower()

        if not txn_loc or not user_city:
            return signals

        if txn_loc != user_city:
            signals["location_mismatch"] = 10.0

            # Check GPS for impossible travel within 24h
            try:
                txn_time = datetime.fromisoformat(txn.timestamp)
            except (ValueError, TypeError):
                return signals

            biotag = self._find_user_biotag(user)
            if biotag and biotag in self.bundle.locations:
                for loc in self.bundle.locations[biotag]:
                    try:
                        loc_time = datetime.fromisoformat(loc.timestamp)
                    except (ValueError, TypeError):
                        continue
                    hours_diff = abs((txn_time - loc_time).total_seconds()) / 3600
                    if hours_diff < 24 and loc.city.strip().lower() != txn_loc:
                        signals["impossible_travel"] = 15.0
                        break

        return signals

    # -- Signal Category 4: Counterparty Anomalies (up to 15pts) -----------

    def _counterparty_signals(self, txn: TransactionRecord) -> dict[str, float]:
        signals: dict[str, float] = {}

        past_recipients = self.sender_recipients.get(txn.sender_id, set())
        all_sender_txns = [
            t for t in self.bundle.transactions
            if t.sender_id == txn.sender_id
        ]

        # First-time recipient (only meaningful if sender has history)
        if len(all_sender_txns) > 1 and txn.recipient_id not in past_recipients:
            signals["first_time_recipient"] = 8.0

        # Unusual transaction type for this sender-recipient pair
        pair_types = set(
            t.transaction_type for t in all_sender_txns
            if t.recipient_id == txn.recipient_id and t.transaction_id != txn.transaction_id
        )
        if pair_types and txn.transaction_type not in pair_types:
            signals["unusual_txn_type"] = 7.0

        return signals

    # -- Signal Category 5: Phishing Correlation (up to 15pts) -------------

    # Tx types where phishing/social-engineering attacks lead to fraud
    _SUSPICIOUS_TX_TYPES = {"e-commerce", "in-person payment", "withdrawal"}

    def _phishing_signals(self, txn: TransactionRecord, user: UserProfile | None) -> dict[str, float]:
        signals: dict[str, float] = {}
        if not user:
            return signals

        # Only apply phishing signals to transaction types susceptible to social engineering.
        # Salary and scheduled rent are automatic — phishing doesn't affect them.
        if txn.transaction_type not in self._SUSPICIOUS_TX_TYPES:
            return signals

        phishing_kw = [
            "urgent", "verify", "suspend", "unauthorized", "confirm your",
            "click here immediately", "account will be", "locked", "expire",
            "act now", "limited time", "customs fee", "pending payment",
        ]

        user_emails = self.bundle.emails.get(user.full_name, [])
        for mail in user_emails:
            lower = mail.lower()
            if sum(1 for kw in phishing_kw if kw in lower) >= 2:
                signals["phishing_email"] = 10.0
                break

        sms_kw = ["verify", "click", "urgent", "prize", "won", "confirm", "suspended"]
        user_sms = self.bundle.sms.get(user.full_name, [])
        for sms_text in user_sms:
            lower = sms_text.lower()
            if sum(1 for kw in sms_kw if kw in lower) >= 2:
                signals["suspicious_sms"] = 5.0
                break

        return signals

    # -- Helpers -----------------------------------------------------------

    def _resolve_user(self, entity_id: str, iban: str) -> UserProfile | None:
        if iban:
            user = self.bundle.user_by_iban.get(iban)
            if user:
                return user
        return self.bundle.user_by_biotag.get(entity_id)

    def _find_user_biotag(self, user: UserProfile) -> str | None:
        for biotag, u in self.bundle.user_by_biotag.items():
            if u.full_name == user.full_name:
                return biotag
        return None

    def _compute_user_stats(self, bundle: DataBundle) -> dict[str, dict]:
        user_amounts: dict[str, list[float]] = defaultdict(list)
        for txn in bundle.transactions:
            user = self._resolve_user_from_bundle(txn.sender_id, txn.sender_iban, bundle)
            if user:
                user_amounts[user.full_name].append(txn.amount)

        stats: dict[str, dict] = {}
        for name, amounts in user_amounts.items():
            avg = sum(amounts) / len(amounts)
            variance = sum((a - avg) ** 2 for a in amounts) / len(amounts) if len(amounts) > 1 else 0
            stats[name] = {"avg_amount": avg, "std_amount": math.sqrt(variance), "count": len(amounts)}
        return stats

    def _build_sender_history(self, bundle: DataBundle) -> dict[str, list[str]]:
        history: dict[str, list[str]] = defaultdict(list)
        for txn in bundle.transactions:
            history[txn.sender_id].append(txn.timestamp)
        return dict(history)

    def _build_sender_recipients(self, bundle: DataBundle) -> dict[str, set[str]]:
        """For each sender, the set of all recipients they've sent to (excluding current txn)."""
        recipients: dict[str, set[str]] = defaultdict(set)
        for txn in bundle.transactions:
            recipients[txn.sender_id].add(txn.recipient_id)
        return dict(recipients)

    def _resolve_user_from_bundle(
        self, entity_id: str, iban: str, bundle: DataBundle
    ) -> UserProfile | None:
        if iban:
            user = bundle.user_by_iban.get(iban)
            if user:
                return user
        return bundle.user_by_biotag.get(entity_id)
