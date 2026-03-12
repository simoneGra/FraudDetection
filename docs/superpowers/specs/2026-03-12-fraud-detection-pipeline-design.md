# Multi-Agent Fraud Detection Pipeline — Design Spec

## Overview

A 4-agent sequential pipeline that classifies each **transaction** in a dataset as fraudulent or legitimate. Uses a hybrid tiered approach: rule-based scoring handles confident cases (zero LLM tokens), while a single batched LLM call resolves ambiguous transactions with rich cross-source context.

**Scoring priorities**: Agentic Efficiency 40%, Accuracy 30%, Economic Impact 30%.

**Output**: one fraudulent Transaction ID per line in an ASCII text file.

## Breaking Change: Transaction-Level Classification

The existing code stubs classify per **entity** (user/account). The challenge requires classifying per **transaction**. This means:

- `EntityFeatures` → `TransactionFeatures` (keyed by transaction_id, not entity_id)
- `Prediction.entity_id` → `Prediction.transaction_id`
- `DataBundle.entity_ids` → `DataBundle.transaction_ids`
- `OutputWriterAgent` outputs transaction IDs, not entity IDs
- `FeatureEngineerAgent` scores each transaction individually (not grouped by entity)
- `CLAUDE.md` must be updated to reflect transaction-level classification

All 4 agent stubs and `main.py` need to be rewritten.

## Data Sources (per dataset)

| File | Format | Contents |
|------|--------|----------|
| `transactions.csv` | CSV | Financial transactions: sender_id, recipient_id, type, amount, location, payment_method, IBANs, balance_after, description, timestamp |
| `users.json` | JSON array | User profiles: name, birth_year, salary, job, IBAN, residence (city/lat/lng), narrative description |
| `locations.json` | JSON array | GPS tracking: `biotag` (lowercase field), timestamp, lat, lng, city |
| `mails.json` | JSON array | Full email content (HTML). Linked to users via `To:` header name matching |
| `sms.json` | JSON array | SMS messages. Linked to users by matching first-name greeting (e.g., "Hi Elizabeth") to user records |

### Entity ID Patterns

- **BioTag** (e.g., `WHTI-LZBT-7CE-WAS-0`): encoded user identifier (initials + city), appears in transactions and locations
- **EMP\***: employers (salary senders)
- **APP\***: apartment/rental agencies
- **HOME\***: housing services
- **BT\***: businesses/services
- **RES\***: restaurants/other services

### Entity Linkage (built at load time)

- BioTag → User: match encoded initials+city to user name+residence
- IBAN → User: direct lookup from `users.json`
- Transaction sender_id/recipient_id → User: via BioTag or IBAN

## Agent 1: DataLoaderAgent

Loads all 5 data files and builds a unified `DataBundle`.

**Inputs**: dataset directory path (resolved from `DATA_FOLDER` env var). Note: actual data files live under a `public/` subdirectory (e.g., `data/training/The Truman Show_train/public/transactions.csv`). The loader must account for this.

**Outputs**: `DataBundle` containing:
- `transactions`: list of `TransactionRecord` (one per CSV row)
- `users`: list of `UserProfile` (from users.json)
- `locations`: dict mapping BioTag → list of location records
- `emails`: dict mapping user name → list of email records
- `sms`: dict mapping user name → list of SMS records
- `user_by_iban`: dict mapping IBAN → `UserProfile`
- `user_by_biotag`: dict mapping BioTag → `UserProfile`
- `transaction_ids`: ordered list of all transaction IDs

**Linkage logic**:
- Parse `To:` header from emails to extract recipient name, match to users.json by first_name + last_name
- Parse SMS body for first-name greetings (e.g., "Hi Elizabeth"), match to users.json by first_name
- Build BioTag → User map by matching BioTag encoded pattern to user name + city

## Agent 2: FeatureEngineerAgent

Computes a risk score (0-100) for each transaction using structural signals only. No LLM calls.

**Inputs**: `DataBundle`

**Outputs**: `dict[transaction_id → TransactionFeatures]`

### TransactionFeatures

- `transaction_id`: str
- `rule_risk_score`: float (0-100)
- `rule_prediction`: int (0 or 1)
- `signals`: dict of signal_name → points (for debugging and LLM context)
- `feature_summary`: str (compact text for LLM prompt)
- `sender_user`: optional UserProfile reference
- `recipient_user`: optional UserProfile reference

### Signal Categories

1. **Amount anomalies (up to 25pts)**: transaction amount vs. user salary, vs. user's average transaction size, vs. typical amount for that transaction type (rent consistency, salary match)

2. **Temporal anomalies (up to 20pts)**: unusual hour-of-day, atypical days, sudden activity bursts, transactions outside normal cadence

3. **Geographic anomalies (up to 25pts)**: cross-reference transaction location with user's GPS data from locations.json around the same timestamp. Flag impossible travel.

4. **Counterparty anomalies (up to 15pts)**: first-time recipient, unusual transaction type for the sender-recipient pair, recipient not in user's established pattern

5. **Phishing correlation (up to 15pts)**: if the sender user received a phishing/scam email or suspicious SMS before the transaction, boost score. Detect phishing via keyword heuristics (urgent, verify, suspended, suspicious URLs).

**Scoring**: points from all categories are summed and clamped to `min(100, max(0, total))`. Categories are additive — a transaction hitting multiple signals accumulates points from each.

### Thresholds

- `rule_risk_score >= 65` → confident fraud (label=1, skip LLM)
- `rule_risk_score <= 20` → confident safe (label=0, skip LLM)
- `20 < score < 65` → ambiguous (send to LLM)

## Agent 3: FraudAnalyzerAgent

Three-tier classification:

1. **Rule-confident fraud** (score >= 65): label=1, zero tokens
2. **Rule-confident safe** (score <= 20): label=0, zero tokens
3. **Ambiguous** (20 < score < 65): batched LLM call

### LLM Call Design

**Single batched call** with all ambiguous transactions. Each gets a compact context block:

```
[TXN_ID] sender=BioTag → recipient=ID
  type=e-commerce amount=170.33 time=2087-01-04T00:00
  score=45 signals: amount_anomaly=15, first_time_recipient=10, late_hour=10
  user_context: Name, job, salary=N, city=City
  recent_phishing: "Subject line" received DATE (if applicable)
```

**System prompt**: classify each transaction as 0 (legitimate) or 1 (fraud), respond with JSON only `{"TXN_ID": 0_or_1, ...}`.

**Chunking**: if ambiguous transactions exceed ~15 per call (estimated ~200 tokens each for context block + ~50 tokens output = ~3750 tokens input), split into chunks. `MAX_TOKENS` in config should be increased to at least 4000 for input+output headroom.

**Fallback**: if LLM call fails, use rule_prediction based on midpoint threshold: `score > (CONFIDENT_SAFE_THRESHOLD + CONFIDENT_FRAUD_THRESHOLD) / 2` → fraud, else safe. This derived value (default 42.5) is computed from config, not hardcoded.

## Agent 4: OutputWriterAgent

Writes fraudulent **Transaction IDs** to output file.

- One transaction_id per line
- Only transactions labeled as fraud (label=1)
- Sorted for deterministic output
- Path: `output/predictions_{DATA_FOLDER}.txt`

**Validation (challenge-defined, not runtime-enforced)**: the challenge considers output invalid if no transactions reported, all transactions reported, or <15% of fraudulent transactions correctly identified. Since ground truth is unknown at runtime, these serve as design constraints — the system should avoid degenerate outputs (all-fraud or all-safe).

## Config Changes

- `DATA_FOLDER` env var resolves to actual dataset folder names (e.g., `"The Truman Show_train"`, `"Brave New World_eval"`)
- Path resolution searches `data/training/` then `data/evaluation/` (already implemented), and appends `public/` to reach actual data files
- Remove hardcoded `TRAIN_DIR = ROOT_DIR / "data" / "training" / "public_lev_1"` — not needed; only `DATA_FOLDER` drives path resolution
- Thresholds remain configurable: `CONFIDENT_FRAUD_THRESHOLD=65`, `CONFIDENT_SAFE_THRESHOLD=20`
- `MAX_TOKENS` increased to 4000 to support batched LLM calls

## Pipeline Flow

```
main.py
  │
  ├─ DataLoaderAgent.run(data_dir)
  │    → DataBundle (transactions, users, locations, emails, sms, linkage maps)
  │
  ├─ FeatureEngineerAgent.run(bundle)
  │    → dict[transaction_id → TransactionFeatures]
  │
  ├─ FraudAnalyzerAgent.run(features, bundle)
  │    → dict[transaction_id → Prediction]
  │    ├─ confident fraud/safe: rule-based, 0 tokens
  │    └─ ambiguous: single batched LLM call with user context
  │
  └─ OutputWriterAgent.run(predictions)
       → output/predictions_{DATA_FOLDER}.txt
```
