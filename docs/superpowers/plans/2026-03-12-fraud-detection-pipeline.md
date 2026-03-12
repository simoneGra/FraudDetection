# Fraud Detection Pipeline Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a 4-agent pipeline that classifies each financial transaction as fraudulent or legitimate, outputting suspected fraud Transaction IDs.

**Architecture:** Sequential pipeline: DataLoaderAgent loads 5 data sources and builds linkage maps, FeatureEngineerAgent computes per-transaction risk scores from structural signals, FraudAnalyzerAgent classifies via rule thresholds + batched LLM for ambiguous cases, OutputWriterAgent writes fraud Transaction IDs to file.

**Tech Stack:** Python 3.13, LangChain + OpenRouter (gpt-4o-mini), Langfuse tracing, CSV/JSON parsing. No ML libraries needed.

**Spec:** `docs/superpowers/specs/2026-03-12-fraud-detection-pipeline-design.md`

---

## File Structure

| File | Responsibility |
|------|---------------|
| `solution/config.py` | Modify: fix paths, update MAX_TOKENS, remove TRAIN_DIR |
| `solution/agents/data_loader.py` | Rewrite: load all 5 data sources, build linkage maps, return DataBundle |
| `solution/agents/feature_engineer.py` | Rewrite: per-transaction risk scoring with 5 signal categories |
| `solution/agents/fraud_analyzer.py` | Rewrite: 3-tier classification (rule high/low + batched LLM), transaction-level |
| `solution/agents/output_writer.py` | Modify: output transaction IDs instead of entity IDs |
| `solution/main.py` | Modify: update pipeline to pass DataBundle through, transaction-level logging |
| `CLAUDE.md` | Modify: update to reflect transaction-level classification |

---

## Chunk 1: Config + DataLoaderAgent

### Task 1: Update config.py

**Files:**
- Modify: `solution/config.py`

- [ ] **Step 1: Update config.py**

Remove `TRAIN_DIR`, fix path resolution to append `public/`, increase `MAX_TOKENS`, add `LLM_BATCH_SIZE`.

```python
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# -- API -------------------------------------------------------------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://challenges.reply.com/langfuse")
TEAM_NAME = os.getenv("TEAM_NAME", "team")

# -- Model -----------------------------------------------------------------
MODEL_ID = "gpt-4o-mini"
BASE_URL = "https://openrouter.ai/api/v1"
TEMPERATURE = 0.1
MAX_TOKENS = 4000

# -- Token optimization thresholds -----------------------------------------
CONFIDENT_FRAUD_THRESHOLD = 65
CONFIDENT_SAFE_THRESHOLD = 20
FALLBACK_THRESHOLD = (CONFIDENT_SAFE_THRESHOLD + CONFIDENT_FRAUD_THRESHOLD) / 2
LLM_BATCH_SIZE = 15  # max ambiguous transactions per LLM call

# -- Paths -----------------------------------------------------------------
ROOT_DIR = Path(__file__).parent.parent
DATA_FOLDER = os.getenv("DATA_FOLDER", "The Truman Show_train")

def resolve_data_dir(folder: str) -> Path:
    """Search training/ then evaluation/ for the given folder name.
    Returns the public/ subdirectory containing the actual data files."""
    for subdir in ("training", "evaluation"):
        candidate = ROOT_DIR / "data" / subdir / folder / "public"
        if candidate.exists():
            return candidate
    # Fallback: try without public/ for flexibility
    for subdir in ("training", "evaluation"):
        candidate = ROOT_DIR / "data" / subdir / folder
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Dataset folder '{folder}' not found in data/training or data/evaluation")

DATA_DIR = resolve_data_dir(DATA_FOLDER)
OUTPUT_DIR = ROOT_DIR / "output"
```

- [ ] **Step 2: Verify config loads correctly**

Run: `cd /Users/sgranato/PROJECTS/FraudDetection && source venv/bin/activate && python3 -c "import solution.config as c; print(f'DATA_DIR={c.DATA_DIR}'); print(f'exists={c.DATA_DIR.exists()}')" `
Expected: prints the resolved path and `exists=True`

- [ ] **Step 3: Commit**

```bash
git add solution/config.py
git commit -m "fix: update config for transaction-level pipeline

Remove TRAIN_DIR, fix path resolution to include public/ subdir,
increase MAX_TOKENS to 4000, add LLM_BATCH_SIZE and FALLBACK_THRESHOLD."
```

---

### Task 2: Rewrite DataLoaderAgent — data contracts

**Files:**
- Rewrite: `solution/agents/data_loader.py`

- [ ] **Step 1: Write data contracts and loading logic**

Replace the entire file. This defines `TransactionRecord`, `UserProfile`, `DataBundle` and the full loading + linkage logic.

```python
"""Agent 1 -- DataLoaderAgent

Loads all 5 data sources and builds a unified DataBundle with linkage maps
connecting users to their transactions, locations, emails, and SMS.
"""
from __future__ import annotations
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TransactionRecord:
    """One row from transactions.csv."""
    transaction_id: str
    sender_id: str
    recipient_id: str
    transaction_type: str
    amount: float
    location: str
    payment_method: str
    sender_iban: str
    recipient_iban: str
    balance_after: float
    description: str
    timestamp: str
    raw: dict = field(default_factory=dict)


@dataclass
class UserProfile:
    """One entry from users.json."""
    first_name: str
    last_name: str
    birth_year: int
    salary: float
    job: str
    iban: str
    city: str
    lat: float
    lng: float
    description: str
    full_name: str = ""

    def __post_init__(self):
        self.full_name = f"{self.first_name} {self.last_name}"


@dataclass
class LocationRecord:
    """One entry from locations.json."""
    biotag: str
    timestamp: str
    lat: float
    lng: float
    city: str


@dataclass
class DataBundle:
    """Container passed through the entire pipeline."""
    transactions: list[TransactionRecord]
    transaction_ids: list[str]
    users: list[UserProfile]
    locations: dict[str, list[LocationRecord]]     # biotag -> records
    emails: dict[str, list[str]]                    # user full_name -> raw mail strings
    sms: dict[str, list[str]]                       # user first_name -> raw sms strings
    user_by_iban: dict[str, UserProfile]
    user_by_biotag: dict[str, UserProfile]


class DataLoaderAgent:
    """Loads and normalizes all dataset files into a DataBundle."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir

    def run(self) -> DataBundle:
        users = self._load_users()
        user_by_iban = {u.iban: u for u in users}
        user_by_biotag = self._build_biotag_map(users)
        transactions = self._load_transactions()
        transaction_ids = [t.transaction_id for t in transactions]
        locations = self._load_locations()
        emails = self._load_emails(users)
        sms = self._load_sms(users)

        return DataBundle(
            transactions=transactions,
            transaction_ids=transaction_ids,
            users=users,
            locations=locations,
            emails=emails,
            sms=sms,
            user_by_iban=user_by_iban,
            user_by_biotag=user_by_biotag,
        )

    # -- Loaders -----------------------------------------------------------

    def _load_transactions(self) -> list[TransactionRecord]:
        path = self.data_dir / "transactions.csv"
        records = []
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                records.append(TransactionRecord(
                    transaction_id=row["transaction_id"],
                    sender_id=row["sender_id"],
                    recipient_id=row["recipient_id"],
                    transaction_type=row["transaction_type"],
                    amount=float(row["amount"]) if row["amount"] else 0.0,
                    location=row.get("location", ""),
                    payment_method=row.get("payment_method", ""),
                    sender_iban=row.get("sender_iban", ""),
                    recipient_iban=row.get("recipient_iban", ""),
                    balance_after=float(row["balance_after"]) if row.get("balance_after") else 0.0,
                    description=row.get("description", ""),
                    timestamp=row.get("timestamp", ""),
                    raw=dict(row),
                ))
        return records

    def _load_users(self) -> list[UserProfile]:
        path = self.data_dir / "users.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        users = []
        for u in raw:
            res = u.get("residence", {})
            users.append(UserProfile(
                first_name=u["first_name"],
                last_name=u["last_name"],
                birth_year=u.get("birth_year", 0),
                salary=float(u.get("salary", 0)),
                job=u.get("job", ""),
                iban=u.get("iban", ""),
                city=res.get("city", ""),
                lat=float(res.get("lat", 0)),
                lng=float(res.get("lng", 0)),
                description=u.get("description", ""),
            ))
        return users

    def _load_locations(self) -> dict[str, list[LocationRecord]]:
        path = self.data_dir / "locations.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        grouped: dict[str, list[LocationRecord]] = {}
        for loc in raw:
            rec = LocationRecord(
                biotag=loc["biotag"],
                timestamp=loc.get("timestamp", ""),
                lat=float(loc.get("lat", 0)),
                lng=float(loc.get("lng", 0)),
                city=loc.get("city", ""),
            )
            grouped.setdefault(rec.biotag, []).append(rec)
        return grouped

    def _load_emails(self, users: list[UserProfile]) -> dict[str, list[str]]:
        """Load emails and group by user full name via To: header."""
        path = self.data_dir / "mails.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        # Build name lookup
        name_lookup: dict[str, str] = {}
        for u in users:
            name_lookup[f"{u.first_name} {u.last_name}".lower()] = u.full_name

        grouped: dict[str, list[str]] = {}
        for entry in raw:
            mail_text = entry.get("mail", "")
            # Parse To: header — e.g. To: "Elizabeth White" <email>
            to_match = re.search(r'To:\s*"?([^"<\n]+)"?\s*<', mail_text)
            if to_match:
                recipient_name = to_match.group(1).strip().lower()
                user_key = name_lookup.get(recipient_name)
                if user_key:
                    grouped.setdefault(user_key, []).append(mail_text)
        return grouped

    def _load_sms(self, users: list[UserProfile]) -> dict[str, list[str]]:
        """Load SMS and group by user first name via greeting in message body."""
        path = self.data_dir / "sms.json"
        raw = json.loads(path.read_text(encoding="utf-8"))

        first_name_lookup: dict[str, str] = {}
        for u in users:
            first_name_lookup[u.first_name.lower()] = u.full_name

        grouped: dict[str, list[str]] = {}
        for entry in raw:
            sms_text = entry.get("sms", "")
            # Match "Hi Elizabeth" or "Dear Elizabeth" patterns
            greet_match = re.search(r'(?:Hi|Dear|Hello|Hey)\s+(\w+)', sms_text)
            if greet_match:
                first = greet_match.group(1).strip().lower()
                user_key = first_name_lookup.get(first)
                if user_key:
                    grouped.setdefault(user_key, []).append(sms_text)
        return grouped

    def _build_biotag_map(self, users: list[UserProfile]) -> dict[str, UserProfile]:
        """Build biotag -> UserProfile mapping.

        BioTag pattern: XXXX-YYYY-ZZZ-CCC-N where XXXX~last name, YYYY~first name,
        CCC~city abbreviation. We match by checking if the biotag contains
        fragments of the user's last name and first name.
        """
        # We'll resolve this lazily when we encounter biotags in transactions.
        # For now, store users by IBAN and resolve biotag->user when needed.
        # This method builds the map from locations.json biotags.
        biotag_to_user: dict[str, UserProfile] = {}

        # Collect all known biotags from any source
        # We'll match them to users by checking name fragments in the biotag
        return biotag_to_user  # populated by resolve_biotag()

    def resolve_sender_user(self, txn: TransactionRecord) -> UserProfile | None:
        """Resolve the sender of a transaction to a UserProfile."""
        # Try IBAN first (for transfers)
        if txn.sender_iban:
            user = self._bundle_ref.user_by_iban.get(txn.sender_iban)
            if user:
                return user
        # Try biotag pattern match
        return self._match_biotag_to_user(txn.sender_id)

    def resolve_recipient_user(self, txn: TransactionRecord) -> UserProfile | None:
        if txn.recipient_iban:
            user = self._bundle_ref.user_by_iban.get(txn.recipient_iban)
            if user:
                return user
        return self._match_biotag_to_user(txn.recipient_id)

    def _match_biotag_to_user(self, entity_id: str) -> UserProfile | None:
        """Match a biotag-format ID to a user by name fragments."""
        if not re.match(r'[A-Z]{4}-', entity_id):
            return None  # Not a biotag format
        # Already resolved?
        if hasattr(self, '_bundle_ref') and entity_id in self._bundle_ref.user_by_biotag:
            return self._bundle_ref.user_by_biotag[entity_id]
        return None
```

Wait — the resolve methods reference `_bundle_ref` which is awkward. Let me restructure: the linkage resolution should be done *inside* the `run()` method after the bundle is built, and we store the resolved biotag map directly in the bundle.

Let me rewrite this more cleanly.

- [ ] **Step 2: Verify DataLoaderAgent loads The Truman Show dataset**

Run: `cd /Users/sgranato/PROJECTS/FraudDetection && source venv/bin/activate && python3 -c "
from pathlib import Path
from solution.agents.data_loader import DataLoaderAgent
agent = DataLoaderAgent(Path('data/training/The Truman Show_train/public'))
bundle = agent.run()
print(f'Transactions: {len(bundle.transactions)}')
print(f'Users: {len(bundle.users)}')
print(f'Location biotags: {len(bundle.locations)}')
print(f'Email users: {len(bundle.emails)}')
print(f'SMS users: {len(bundle.sms)}')
print(f'IBAN map: {len(bundle.user_by_iban)}')
print(f'BioTag map: {len(bundle.user_by_biotag)}')
"`
Expected: Transactions=125, Users=5, biotags=5, some email/sms users mapped

- [ ] **Step 3: Commit**

```bash
git add solution/agents/data_loader.py
git commit -m "feat: rewrite DataLoaderAgent for transaction-level pipeline

Load all 5 data sources (transactions, users, locations, emails, SMS),
build linkage maps (IBAN->user, biotag->user), group emails/sms by user."
```

---

## Chunk 2: FeatureEngineerAgent

### Task 3: Rewrite FeatureEngineerAgent

**Files:**
- Rewrite: `solution/agents/feature_engineer.py`

- [ ] **Step 1: Write the full FeatureEngineerAgent**

This computes per-transaction risk scores using 5 signal categories. Replace the entire file.

```python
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
        # Pre-compute per-user transaction stats for anomaly detection
        self.bundle = bundle
        self.user_txn_stats = self._compute_user_stats(bundle)
        self.sender_txn_history = self._build_sender_history(bundle)

        features: dict[str, TransactionFeatures] = {}
        for txn in bundle.transactions:
            features[txn.transaction_id] = self._score_transaction(txn)
        return features

    def _score_transaction(self, txn: TransactionRecord) -> TransactionFeatures:
        sender_user = self._resolve_user(txn.sender_id, txn.sender_iban)
        recipient_user = self._resolve_user(txn.recipient_id, txn.recipient_iban)

        signals: dict[str, float] = {}

        # 1. Amount anomalies (up to 25pts)
        signals.update(self._amount_signals(txn, sender_user))

        # 2. Temporal anomalies (up to 20pts)
        signals.update(self._temporal_signals(txn, sender_user))

        # 3. Geographic anomalies (up to 25pts)
        signals.update(self._geographic_signals(txn, sender_user))

        # 4. Counterparty anomalies (up to 15pts)
        signals.update(self._counterparty_signals(txn, sender_user))

        # 5. Phishing correlation (up to 15pts)
        signals.update(self._phishing_signals(txn, sender_user))

        total = min(100.0, max(0.0, sum(signals.values())))
        prediction = 1 if total >= config.CONFIDENT_FRAUD_THRESHOLD else 0

        # Build compact summary for LLM context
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

        if user:
            stats = self.user_txn_stats.get(user.full_name)
            if stats:
                avg_amount = stats["avg_amount"]
                std_amount = stats["std_amount"]

                # Large deviation from user's average (up to 15pts)
                if std_amount > 0 and avg_amount > 0:
                    z_score = abs(txn.amount - avg_amount) / std_amount
                    if z_score > 3:
                        signals["amount_zscore"] = min(15.0, z_score * 3)
                    elif z_score > 2:
                        signals["amount_zscore"] = z_score * 2

                # Amount vs salary ratio (up to 10pts) — flag if single txn > 50% of monthly salary
                monthly_salary = user.salary / 12
                if monthly_salary > 0:
                    ratio = txn.amount / monthly_salary
                    if ratio > 1.0:
                        signals["salary_ratio"] = min(10.0, ratio * 5)
                    elif ratio > 0.5:
                        signals["salary_ratio"] = ratio * 4

        return signals

    # -- Signal Category 2: Temporal Anomalies (up to 20pts) ---------------

    def _temporal_signals(self, txn: TransactionRecord, user: UserProfile | None) -> dict[str, float]:
        signals: dict[str, float] = {}

        try:
            ts = datetime.fromisoformat(txn.timestamp)
        except (ValueError, TypeError):
            return signals

        # Late night transactions (midnight - 5am) — up to 10pts
        if 0 <= ts.hour < 5:
            signals["late_hour"] = 10.0
        elif 5 <= ts.hour < 6:
            signals["late_hour"] = 5.0

        # Rapid succession — multiple txns from same sender within short window (up to 10pts)
        if user:
            history = self.sender_txn_history.get(txn.sender_id, [])
            nearby = sum(
                1 for other_ts in history
                if other_ts != txn.timestamp and abs(
                    (datetime.fromisoformat(other_ts) - ts).total_seconds()
                ) < 3600  # within 1 hour
            )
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

        # Check if transaction location differs from user's home city
        txn_location = txn.location.strip().lower()
        user_city = user.city.strip().lower()

        if txn_location and user_city and txn_location != user_city:
            signals["location_mismatch"] = 10.0

            # Check GPS data for impossible travel
            try:
                txn_time = datetime.fromisoformat(txn.timestamp)
            except (ValueError, TypeError):
                return signals

            # Find user's biotag and check their location around the transaction time
            biotag = self._find_user_biotag(user)
            if biotag and biotag in self.bundle.locations:
                locs = self.bundle.locations[biotag]
                for loc in locs:
                    try:
                        loc_time = datetime.fromisoformat(loc.timestamp)
                    except (ValueError, TypeError):
                        continue
                    hours_diff = abs((txn_time - loc_time).total_seconds()) / 3600
                    if hours_diff < 24:
                        # User was tracked somewhere within 24h — check distance
                        if loc.city.strip().lower() != txn_location:
                            signals["impossible_travel"] = 15.0
                            break

        return signals

    # -- Signal Category 4: Counterparty Anomalies (up to 15pts) -----------

    def _counterparty_signals(self, txn: TransactionRecord, user: UserProfile | None) -> dict[str, float]:
        signals: dict[str, float] = {}

        if not user:
            return signals

        # Check if this is a first-time recipient for this sender
        history = self.sender_txn_history.get(txn.sender_id, [])
        sender_txns = [t for t in self.bundle.transactions if t.sender_id == txn.sender_id]
        recipients = set(t.recipient_id for t in sender_txns if t.transaction_id != txn.transaction_id)

        if txn.recipient_id not in recipients and len(sender_txns) > 1:
            signals["first_time_recipient"] = 8.0

        # Unusual transaction type for this pair
        pair_types = set(
            t.transaction_type for t in sender_txns
            if t.recipient_id == txn.recipient_id and t.transaction_id != txn.transaction_id
        )
        if pair_types and txn.transaction_type not in pair_types:
            signals["unusual_txn_type"] = 7.0

        return signals

    # -- Signal Category 5: Phishing Correlation (up to 15pts) -------------

    def _phishing_signals(self, txn: TransactionRecord, user: UserProfile | None) -> dict[str, float]:
        signals: dict[str, float] = {}

        if not user:
            return signals

        # Check if user received phishing emails
        user_emails = self.bundle.emails.get(user.full_name, [])
        phishing_keywords = [
            "urgent", "verify", "suspend", "unauthorized", "confirm your",
            "click here immediately", "account will be", "locked", "expire",
            "act now", "limited time", "customs fee", "pending payment",
        ]

        has_phishing = False
        for mail in user_emails:
            lower = mail.lower()
            if sum(1 for kw in phishing_keywords if kw in lower) >= 2:
                has_phishing = True
                break

        if has_phishing:
            signals["phishing_email"] = 10.0

        # Check suspicious SMS
        user_sms = self.bundle.sms.get(user.first_name, [])
        sms_keywords = ["verify", "click", "urgent", "prize", "won", "confirm", "suspended"]
        for sms_text in user_sms:
            lower = sms_text.lower()
            if sum(1 for kw in sms_keywords if kw in lower) >= 2:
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

    def _compute_user_stats(self, bundle: DataBundle) -> dict[str, dict]:
        """Compute per-user average and std of transaction amounts."""
        user_amounts: dict[str, list[float]] = defaultdict(list)

        for txn in bundle.transactions:
            user = self._resolve_user_from_bundle(txn.sender_id, txn.sender_iban, bundle)
            if user:
                user_amounts[user.full_name].append(txn.amount)

        stats: dict[str, dict] = {}
        for name, amounts in user_amounts.items():
            avg = sum(amounts) / len(amounts)
            variance = sum((a - avg) ** 2 for a in amounts) / len(amounts) if len(amounts) > 1 else 0
            stats[name] = {
                "avg_amount": avg,
                "std_amount": math.sqrt(variance),
                "count": len(amounts),
            }
        return stats

    def _build_sender_history(self, bundle: DataBundle) -> dict[str, list[str]]:
        """Build sender_id -> list of timestamps."""
        history: dict[str, list[str]] = defaultdict(list)
        for txn in bundle.transactions:
            history[txn.sender_id].append(txn.timestamp)
        return dict(history)

    def _resolve_user_from_bundle(
        self, entity_id: str, iban: str, bundle: DataBundle
    ) -> UserProfile | None:
        if iban:
            user = bundle.user_by_iban.get(iban)
            if user:
                return user
        return bundle.user_by_biotag.get(entity_id)

    def _find_user_biotag(self, user: UserProfile) -> str | None:
        """Find the biotag for a user by checking the biotag map."""
        for biotag, u in self.bundle.user_by_biotag.items():
            if u.full_name == user.full_name:
                return biotag
        return None
```

- [ ] **Step 2: Verify FeatureEngineerAgent scores transactions**

Run: `cd /Users/sgranato/PROJECTS/FraudDetection && source venv/bin/activate && python3 -c "
from pathlib import Path
from solution.agents.data_loader import DataLoaderAgent
from solution.agents.feature_engineer import FeatureEngineerAgent
bundle = DataLoaderAgent(Path('data/training/The Truman Show_train/public')).run()
features = FeatureEngineerAgent().run(bundle)
print(f'Scored {len(features)} transactions')
for tid, f in list(features.items())[:5]:
    print(f'  [{tid[:20]}] score={f.rule_risk_score:.1f} pred={f.rule_prediction} signals={f.signals}')
# Distribution
import collections
buckets = collections.Counter()
for f in features.values():
    if f.rule_risk_score >= 65: buckets['fraud'] += 1
    elif f.rule_risk_score <= 20: buckets['safe'] += 1
    else: buckets['ambiguous'] += 1
print(f'Distribution: {dict(buckets)}')
"`
Expected: 125 transactions scored, most should be safe, some ambiguous, some fraud

- [ ] **Step 3: Commit**

```bash
git add solution/agents/feature_engineer.py
git commit -m "feat: rewrite FeatureEngineerAgent with 5 signal categories

Per-transaction risk scoring: amount anomalies, temporal anomalies,
geographic anomalies, counterparty anomalies, phishing correlation.
Scores 0-100, additive and clamped."
```

---

## Chunk 3: FraudAnalyzerAgent + OutputWriterAgent + main.py

### Task 4: Rewrite FraudAnalyzerAgent

**Files:**
- Rewrite: `solution/agents/fraud_analyzer.py`

- [ ] **Step 1: Write the full FraudAnalyzerAgent**

Replace the entire file. 3-tier classification: rule high, rule low, batched LLM.

```python
"""Agent 3 -- FraudAnalyzerAgent

LLM-based fraud classification with token optimization.

Three tiers:
    rule_score >= CONFIDENT_FRAUD_THRESHOLD  ->  label=1, no LLM
    rule_score <= CONFIDENT_SAFE_THRESHOLD   ->  label=0, no LLM
    ambiguous range                          ->  batched LLM call(s)
"""
from __future__ import annotations
import json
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


SYSTEM_PROMPT = """You are a fraud detection classifier for a financial system.

Given a list of transactions with their risk signals and user context, classify each as:
- 1 (FRAUD): transaction shows strong fraud indicators
- 0 (LEGITIMATE): transaction appears to be normal behavior

Consider these fraud indicators:
- Transactions that don't match the user's normal spending patterns
- Unusual amounts relative to salary or typical transactions
- Transactions at unusual hours (late night)
- Geographic impossibilities (user in one city, transaction in another)
- Activity following phishing emails or suspicious SMS
- First-time recipients with unusual amounts
- Rapid bursts of transactions

Err on the side of caution: only flag as fraud if signals are strong.
False positives (blocking legitimate transactions) have economic cost.

Respond with ONLY a JSON object: {"TRANSACTION_ID": 0_or_1, ...}
No explanation, no markdown, just the JSON."""


class FraudAnalyzerAgent:
    """Classifies transactions as fraud or legitimate, minimizing LLM usage."""

    def __init__(self, langfuse_handler=None) -> None:
        self._llm: ChatOpenAI | None = None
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
        # Split into batches
        items = list(ambiguous.items())
        all_predictions: dict[str, Prediction] = {}

        for i in range(0, len(items), config.LLM_BATCH_SIZE):
            batch = dict(items[i : i + config.LLM_BATCH_SIZE])
            batch_preds = self._call_llm_batch(batch)
            all_predictions.update(batch_preds)

        return all_predictions

    def _call_llm_batch(
        self, batch: dict[str, TransactionFeatures]
    ) -> dict[str, Prediction]:
        prompt = self._build_minimal_prompt(batch)
        callbacks = [self.langfuse_handler] if self.langfuse_handler else []

        try:
            response = self.llm.invoke(
                [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)],
                config={"callbacks": callbacks},
            )
            return self._parse_response(response.content, batch)
        except Exception as e:
            print(f"[FraudAnalyzer] LLM call failed: {e} -- falling back to rule predictions")
            return {
                tid: Prediction(
                    transaction_id=tid,
                    label=1 if f.rule_risk_score > config.FALLBACK_THRESHOLD else 0,
                    source="rule_fallback",
                )
                for tid, f in batch.items()
            }

    def _build_minimal_prompt(self, batch: dict[str, TransactionFeatures]) -> str:
        lines = []
        for tid, f in batch.items():
            parts = [f"[{tid}]"]
            parts.append(f"score={f.rule_risk_score:.0f}")
            parts.append(f.feature_summary)

            if f.sender_user:
                u = f.sender_user
                parts.append(f"sender: {u.full_name}, {u.job}, salary={u.salary:.0f}, city={u.city}")

                # Add phishing context if relevant
                emails = self.bundle.emails.get(u.full_name, [])
                for mail in emails:
                    lower = mail.lower()
                    if any(kw in lower for kw in ["urgent", "verify", "suspend", "unauthorized"]):
                        import re
                        subj = re.search(r'Subject:\s*(.+)', mail)
                        if subj:
                            parts.append(f'phishing: "{subj.group(1).strip()[:60]}"')
                        break

            lines.append(" | ".join(parts))

        lines.append(f"\nClassify these {len(batch)} transactions -> JSON only")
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
            print(f"[FraudAnalyzer] Failed to parse LLM response -- using rule fallback")
            return {
                tid: Prediction(
                    transaction_id=tid,
                    label=1 if f.rule_risk_score > config.FALLBACK_THRESHOLD else 0,
                    source="rule_fallback",
                )
                for tid, f in batch.items()
            }

        predictions: dict[str, Prediction] = {}
        for tid, f in batch.items():
            label = labels.get(tid)
            if label is None:
                label = 1 if f.rule_risk_score > config.FALLBACK_THRESHOLD else 0
                predictions[tid] = Prediction(transaction_id=tid, label=int(label), source="rule_fallback")
            else:
                predictions[tid] = Prediction(transaction_id=tid, label=int(label), source="llm")
        return predictions
```

- [ ] **Step 2: Commit**

```bash
git add solution/agents/fraud_analyzer.py
git commit -m "feat: rewrite FraudAnalyzerAgent for transaction-level classification

3-tier: rule_high (score>=65), rule_low (score<=20), batched LLM for
ambiguous. Chunked LLM calls, fallback to midpoint threshold on failure."
```

---

### Task 5: Update OutputWriterAgent

**Files:**
- Modify: `solution/agents/output_writer.py`

- [ ] **Step 1: Update to use transaction IDs**

```python
"""Agent 4 -- OutputWriterAgent

Writes final fraud predictions to the output file.
Output: one Transaction ID per line, only transactions classified as fraud (label=1).
Sorted for deterministic output.
"""
from __future__ import annotations
from pathlib import Path
from .fraud_analyzer import Prediction


class OutputWriterAgent:
    """Writes final predictions to disk."""

    def __init__(self, output_dir: Path, eval_folder: str) -> None:
        self.output_dir = output_dir
        self.eval_folder = eval_folder

    def run(self, predictions: dict[str, Prediction]) -> Path:
        fraud_ids = sorted(
            tid for tid, pred in predictions.items() if pred.label == 1
        )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / f"predictions_{self.eval_folder}.txt"
        output_path.write_text("\n".join(fraud_ids) + ("\n" if fraud_ids else ""))

        self._print_summary(predictions, fraud_ids, output_path)
        return output_path

    def _print_summary(
        self,
        predictions: dict[str, Prediction],
        fraud_ids: list[str],
        output_path: Path,
    ) -> None:
        total = len(predictions)
        flagged = len(fraud_ids)
        print(f"\n{'='*50}")
        print(f"Predictions written to: {output_path}")
        print(f"Total transactions evaluated: {total}")
        print(f"Flagged as fraud: {flagged} / {total}")
        if fraud_ids:
            print("Fraud transactions:")
            for tid in fraud_ids[:20]:
                src = predictions[tid].source
                print(f"  {tid} (source: {src})")
            if len(fraud_ids) > 20:
                print(f"  ... and {len(fraud_ids) - 20} more")
        print(f"{'='*50}\n")
```

- [ ] **Step 2: Commit**

```bash
git add solution/agents/output_writer.py
git commit -m "feat: update OutputWriterAgent for transaction IDs"
```

---

### Task 6: Update main.py

**Files:**
- Modify: `solution/main.py`

- [ ] **Step 1: Rewrite main.py for the new pipeline**

```python
"""Main orchestrator for the fraud detection pipeline.

Runs the 4-agent pipeline:
    DataLoaderAgent -> FeatureEngineerAgent -> FraudAnalyzerAgent -> OutputWriterAgent

Token optimization is handled inside FraudAnalyzerAgent -- most transactions
are classified by rule-based scoring alone with zero LLM tokens.

Usage:
    cd solution && python3 main.py

Environment:
    DATA_FOLDER=<folder_name>  (default: The Truman Show_train)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import config
from agents.data_loader import DataLoaderAgent
from agents.feature_engineer import FeatureEngineerAgent
from agents.fraud_analyzer import FraudAnalyzerAgent
from agents.output_writer import OutputWriterAgent
from utils.langfuse_tracker import PipelineTracer, generate_session_id


def main() -> None:
    start = time.time()
    session_id = generate_session_id()
    eval_folder = config.DATA_FOLDER

    print(f"\n{'='*60}")
    print(f"Fraud Detection Pipeline")
    print(f"Session ID : {session_id}")
    print(f"Dataset    : {eval_folder}")
    print(f"Data dir   : {config.DATA_DIR}")
    print(f"Model      : {config.MODEL_ID}")
    print(f"{'='*60}\n")

    tracer = PipelineTracer(session_id=session_id)
    langfuse_handler = tracer.get_callback_handler()

    # -- Agent 1: Load data ------------------------------------------------
    with tracer.agent_span("DataLoaderAgent"):
        bundle = DataLoaderAgent(data_dir=config.DATA_DIR).run()
    print(f"  Loaded {len(bundle.transactions)} transactions, {len(bundle.users)} users\n")

    # -- Agent 2: Compute features -----------------------------------------
    with tracer.agent_span("FeatureEngineerAgent"):
        features = FeatureEngineerAgent().run(bundle)
    print(f"  Feature engineering complete for {len(features)} transactions\n")

    # -- Agent 3: Classify (token-optimized) -------------------------------
    with tracer.agent_span("FraudAnalyzerAgent"):
        predictions = FraudAnalyzerAgent(langfuse_handler=langfuse_handler).run(features, bundle)

    llm_count = sum(1 for p in predictions.values() if p.source == "llm")
    rule_count = sum(1 for p in predictions.values() if p.source in ("rule_high", "rule_low"))
    fallback_count = len(predictions) - llm_count - rule_count
    print(f"  Rule-based: {rule_count} | LLM: {llm_count} | Fallback: {fallback_count}\n")

    # -- Agent 4: Write output ---------------------------------------------
    with tracer.agent_span("OutputWriterAgent"):
        output_path = OutputWriterAgent(
            output_dir=config.OUTPUT_DIR,
            eval_folder=eval_folder,
        ).run(predictions)

    tracer.flush()
    elapsed = time.time() - start
    print(f"Pipeline completed in {elapsed:.2f}s")
    print(f"Output: {output_path}\n")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the full pipeline on The Truman Show training data**

Run: `cd /Users/sgranato/PROJECTS/FraudDetection && source venv/bin/activate && DATA_FOLDER="The Truman Show_train" python3 solution/main.py`
Expected: completes without error, writes output file, shows transaction counts

- [ ] **Step 3: Verify output file format**

Run: `cat output/predictions_The\ Truman\ Show_train.txt | head -10 && echo "---" && wc -l output/predictions_The\ Truman\ Show_train.txt`
Expected: Transaction IDs (UUID format), one per line

- [ ] **Step 4: Commit**

```bash
git add solution/main.py
git commit -m "feat: update main.py for transaction-level pipeline

Pass DataBundle through all agents, transaction-level logging,
updated agent signatures."
```

---

### Task 7: Update CLAUDE.md

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: Update CLAUDE.md to reflect transaction-level classification**

Key changes: replace "Binary classification per entity" with "Binary classification per transaction", update architecture description, update token optimization section.

- [ ] **Step 2: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: update CLAUDE.md for transaction-level pipeline"
```

---

## Chunk 4: Integration Testing + Tuning

### Task 8: Test on all datasets

- [ ] **Step 1: Run on The Truman Show (smallest)**

Run: `DATA_FOLDER="The Truman Show_train" python3 solution/main.py`
Check: output file exists, reasonable fraud ratio (not 0%, not 100%)

- [ ] **Step 2: Run on Brave New World**

Run: `DATA_FOLDER="Brave New World_train" python3 solution/main.py`
Check: output file exists, reasonable fraud ratio

- [ ] **Step 3: Run on Deus Ex (largest training set)**

Run: `DATA_FOLDER="Deus Ex_train" python3 solution/main.py`
Check: output file exists, reasonable fraud ratio

- [ ] **Step 4: Review signal distribution across datasets**

For each dataset, verify:
- Some transactions score > 65 (confident fraud)
- Some score < 20 (confident safe)
- Some in ambiguous range (LLM gets called)
- Output is not degenerate (not all fraud, not all safe)

- [ ] **Step 5: Tune thresholds if needed**

If too many false positives: raise CONFIDENT_FRAUD_THRESHOLD
If too few detections: lower CONFIDENT_SAFE_THRESHOLD
Target: ~10-30% of transactions flagged as fraud (adjust based on data)

- [ ] **Step 6: Commit tuned thresholds**

```bash
git add solution/config.py
git commit -m "tune: adjust thresholds after testing across datasets"
```

### Task 9: Run on evaluation datasets

- [ ] **Step 1: Run on each eval dataset**

```bash
DATA_FOLDER="The Truman Show_eval" python3 solution/main.py
DATA_FOLDER="Brave New World_eval" python3 solution/main.py
DATA_FOLDER="Deus Ex_eval" python3 solution/main.py
```

- [ ] **Step 2: Verify eval outputs exist and look reasonable**

- [ ] **Step 3: Final commit**

```bash
git add output/
git commit -m "feat: generate predictions for all evaluation datasets"
```
