# Multi-Agent Fraud Detection

> Reply Challenge — Sandbox 2026

Binary classification per transaction: `0` = legitimate, `1` = fraud.

**Scoring:**
| Criterion | Weight |
|-----------|--------|
| Detection Accuracy | 30% |
| Economic Impact Assessment | 30% |
| Agentic Efficiency & Optimization | 40% |

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Pipeline Walkthrough](#pipeline-walkthrough)
   - [Agent 1 — DataLoaderAgent](#agent-1--dataloaderagent)
   - [Agent 2 — FeatureEngineerAgent](#agent-2--featureengineeragent)
   - [Agent 3 — FraudAnalyzerAgent](#agent-3--fraudanalyzeragent)
   - [Agent 4 — OutputWriterAgent](#agent-4--outputwriteragent)
3. [Token Optimization Strategy](#token-optimization-strategy)
4. [Data Sources](#data-sources)
5. [Observability (Langfuse)](#observability-langfuse)
6. [Setup & Usage](#setup--usage)
7. [Configuration Reference](#configuration-reference)
8. [Project Structure](#project-structure)

---

## Architecture Overview

The pipeline is a 4-agent sequential chain. Every transaction flows through all four agents; LLM calls happen only in Agent 3 and only for ambiguous cases.

```
┌─────────────────┐     DataBundle      ┌──────────────────────┐
│ DataLoaderAgent │ ──────────────────► │ FeatureEngineerAgent │
└─────────────────┘                     └──────────────────────┘
                                                   │
                                          dict[id → Features]
                                                   │
                                                   ▼
                                        ┌─────────────────────┐
                                        │  FraudAnalyzerAgent │
                                        │  ┌───────────────┐  │
                                        │  │ rule_score≤22 │──┼──► label=0 (no LLM)
                                        │  │ rule_score≥40 │──┼──► label=1 (no LLM)
                                        │  │  ambiguous    │──┼──► batched LLM call
                                        │  └───────────────┘  │
                                        └─────────────────────┘
                                                   │
                                          dict[id → Prediction]
                                                   │
                                                   ▼
                                        ┌─────────────────────┐
                                        │  OutputWriterAgent  │
                                        └─────────────────────┘
                                                   │
                                     predictions_<DATASET>.txt
```

| Agent | LLM? | Output |
|-------|------|--------|
| DataLoaderAgent | No | `DataBundle` — unified view of all 5 data sources |
| FeatureEngineerAgent | No | Rule-based risk score (0–100) per transaction |
| FraudAnalyzerAgent | Only for ambiguous | `Prediction` (label + source) per transaction |
| OutputWriterAgent | No | Sorted list of fraud transaction IDs |

---

## Pipeline Walkthrough

### Agent 1 — DataLoaderAgent

**File:** `solution/agents/data_loader.py`

Loads all five data sources into strongly-typed Python dataclasses and builds the linkage maps needed by downstream agents.

**Data loaded:**

| Source | Type | Key fields |
|--------|------|------------|
| `transactions.csv` | `TransactionRecord` | `transaction_id`, `sender_id`, `recipient_id`, `amount`, `transaction_type`, `location`, `sender_iban`, `recipient_iban`, `timestamp` |
| `users.json` | `UserProfile` | `full_name`, `salary`, `job`, `iban`, `city`, `lat`, `lng`, `description` |
| `locations.json` | `LocationRecord` | `biotag`, `city`, `lat`, `lng`, `timestamp` |
| `mails.json` | raw string | Full RFC 2822 email (headers + body) |
| `sms.json` | raw string | SMS with From/To/Date/Message fields |

**Linkage maps built:**

- `user_by_iban` — `IBAN → UserProfile`; enables sender/recipient enrichment on every transaction.
- `user_by_biotag` — `biotag → UserProfile`; biotags appear as `sender_id`/`recipient_id` in transactions and match users via a regex pattern (`[A-Z]{4}-[A-Z]{4}-\w{2,3}-[A-Z]{3}-\d`).
- `locations` — `biotag → [LocationRecord]`; GPS history for impossible-travel detection.
- `emails` — `user_full_name → [raw_email]`; matched by parsing the `To:` header.
- `sms` — `user_full_name → [raw_sms]`; matched by parsing the greeting line (`Hi <first_name>`).

**Output:** A single `DataBundle` passed to Agent 2.

---

### Agent 2 — FeatureEngineerAgent

**File:** `solution/agents/feature_engineer.py`

Computes a rule-based **risk score** (0–100) for every transaction using five independent signal categories. No LLM is involved. The score drives the branching decision in Agent 3.

#### Scoring formula

```
rule_risk_score = min(100, max(0,
    amount_signals      (0–25 pts)
  + temporal_signals    (0–20 pts)
  + geographic_signals  (0–25 pts)
  + counterparty_signals (0–15 pts)
  + phishing_signals    (0–15 pts)
))
```

#### Signal categories

**1. Amount anomalies (max 25 pts)**

| Condition | Points |
|-----------|--------|
| Z-score vs sender history > 3σ | `min(15, z × 3)` |
| Z-score vs sender history > 2σ | `z × 2` |
| Amount > 1× monthly salary (salary/12) | `min(10, ratio × 5)` |
| Amount > 0.5× monthly salary | `ratio × 4` |

*Monthly salary is computed as `annual_salary / 12`. Z-score requires at least 3 prior transactions from the same sender.*

**2. Temporal anomalies (max 20 pts)**

| Condition | Points |
|-----------|--------|
| Timestamp between 00:00–05:00 | 10 |
| Timestamp between 05:00–06:00 | 5 |
| ≥ 3 transactions from same sender within 1 hour | 10 |
| ≥ 2 transactions from same sender within 1 hour | 5 |

**3. Geographic anomalies (max 25 pts)**

| Condition | Points |
|-----------|--------|
| Transaction `location` ≠ user's registered `city` | 10 |
| GPS biotag record places user in a different city within 24 h | 15 |

*Impossible-travel check: scans the sender's `locations` history for any record within ±24 hours of the transaction where the recorded city differs from the transaction location.*

**4. Counterparty anomalies (max 15 pts)**

| Condition | Points |
|-----------|--------|
| Recipient has never received from this sender before (sender has prior history) | 8 |
| Sender–recipient pair has history but this transaction uses a different `transaction_type` | 7 |

**5. Phishing correlation (max 15 pts)**

*Only applied to transaction types that are susceptible to social engineering: `e-commerce`, `in-person payment`, `withdrawal`. Salary and rent payments are excluded.*

| Condition | Keywords checked | Threshold | Points |
|-----------|-----------------|-----------|--------|
| Phishing email found in sender's inbox | `urgent`, `verify`, `suspend`, `unauthorized`, `confirm your`, `click here immediately`, `account will be`, `locked`, `expire`, `act now`, `limited time`, `customs fee`, `pending payment` | ≥ 2 keywords | 10 |
| Suspicious SMS found for sender | `verify`, `click`, `urgent`, `prize`, `won`, `confirm`, `suspended` | ≥ 2 keywords | 5 |

**Output:** `dict[transaction_id → TransactionFeatures]` containing:
- `rule_risk_score` (float)
- `signals` (dict of per-signal scores for debugging)
- `feature_summary` (compact string used in LLM prompts)
- `sender_user` (linked `UserProfile`, if found)

---

### Agent 3 — FraudAnalyzerAgent

**File:** `solution/agents/fraud_analyzer.py`

Classifies transactions using a **3-tier strategy** that minimises LLM token consumption.

#### Classification tiers

```
Rule score    0 ──────── 22 ─────────────── 40 ──────── 100
             SAFE        │   AMBIGUOUS       │    FRAUD
           label=0       │  (LLM call)       │   label=1
         source=rule_low │                   │ source=rule_high
                         └───────────────────┘
                           batched LLM calls
                           source=llm
```

| Tier | Condition | Action | Source tag |
|------|-----------|--------|------------|
| Confident safe | `score ≤ 22` | label=0, skip LLM | `rule_low` |
| Confident fraud | `score ≥ 40` | label=1, skip LLM | `rule_high` |
| Ambiguous | `22 < score < 40` | send to LLM | `llm` |
| LLM failure | parse error / exception | use midpoint threshold (31.0) | `rule_fallback` |

#### LLM batching

Ambiguous transactions are grouped into batches of up to `LLM_BATCH_SIZE=25` and sent in a single API call each. This minimises round-trips to OpenRouter.

**Prompt format (minimal to save tokens):**
```
{txn_id} s={score:.0f} {feature_summary} {signal_key}={value} ... u={job},{salary}k,{city} phish={subject}
JSON:
```

**LLM response format:**
```json
{"txn_id_1": 1, "txn_id_2": 0, ...}
```

**Model:** `meta-llama/llama-3.1-8b-instruct` via OpenRouter
**Temperature:** 0.1 (deterministic)
**Max tokens:** 4000

The Langfuse `CallbackHandler` is attached to every LLM call so that generation-level traces (prompt tokens, completion tokens, latency) are recorded in the challenge's Langfuse dashboard.

---

### Agent 4 — OutputWriterAgent

**File:** `solution/agents/output_writer.py`

Writes the final predictions to disk.

- Collects all `transaction_id`s where `label == 1`.
- Sorts them alphabetically for deterministic, diff-friendly output.
- Writes one ID per line to `output/predictions_<DATA_FOLDER>.txt`.
- Prints a summary: total transactions, fraud count, percentage, breakdown by source (`rule_high`, `rule_low`, `llm`, `rule_fallback`).

---

## Token Optimization Strategy

The 40% scoring weight on **Agentic Efficiency** means minimising LLM token usage is critical.

| Mechanism | Effect |
|-----------|--------|
| Rule-based pre-filter | Transactions with clear scores (≤22 or ≥40) never reach the LLM |
| Batching | Up to 25 ambiguous transactions per LLM call instead of one call each |
| Minimal prompt format | Compact per-transaction lines (no verbose descriptions) |
| Small model | `llama-3.1-8b-instruct` is fast and cheap for structured JSON output |
| Conservative thresholds | Wide confident zones leave fewer transactions in the ambiguous range |

**Expected token split:** The majority of transactions are classified by rules alone. Only transactions in the 22–40 score band require LLM judgment.

---

## Data Sources

Each dataset lives in `data/training/<name>/public/` or `data/evaluation/<name>/public/`.

**Available datasets:**

| Name | Split |
|------|-------|
| `The Truman Show_train` | Training |
| `Brave New World_train` | Training |
| `Deus Ex_train` | Training |
| `The Truman Show_eval` | Evaluation |
| `Brave New World_eval` | Evaluation |
| `Deus Ex_eval` | Evaluation |

**File schemas:**

`transactions.csv`
```
transaction_id, sender_id, recipient_id, transaction_type, amount,
location, payment_method, sender_iban, recipient_iban,
balance_after, description, timestamp
```

`users.json`
```json
{
  "first_name": "...", "last_name": "...", "birth_year": 1990,
  "salary": 42000, "job": "Engineer", "iban": "IT...",
  "residence": { "city": "Milan", "lat": "45.46", "lng": "9.19" },
  "description": "..."
}
```

`locations.json`
```json
{ "biotag": "ABCD-EFGH-1A2-MIL-0", "timestamp": "...", "lat": 45.46, "lng": 9.19, "city": "Milan" }
```
Biotag pattern: `[A-Z]{4}-[A-Z]{4}-\w{2,3}-[A-Z]{3}-\d`

`mails.json`
```json
{ "mail": "From: ...\nTo: \"Jane Doe\" <...>\nSubject: ...\n\nBody..." }
```
Linked to users via the `To:` header name.

`sms.json`
```json
{ "sms": "From: ...\nTo: ...\nDate: ...\nMessage: Hi Jane, ..." }
```
Linked to users via the first-name greeting (`Hi <name>`).

---

## Observability (Langfuse)

**Framework:** Langfuse v4 (OpenTelemetry-based)
**Dashboard:** `https://challenges.reply.com/langfuse`

Every pipeline run creates a **session** on Langfuse with:
- **Session ID format:** `{TEAM_NAME}-{ULID}` — unique per run, printed to stdout at startup
- A root `agent` span named `fraud_detection_pipeline`
- Four child `span` observations, one per agent
- Generation-level traces for every LLM batch call (token counts, latency, prompt/completion)

**How it works (`solution/utils/langfuse_tracker.py`):**

```python
with PipelineTracer(session_id=session_id) as tracer:
    # __enter__ opens the root span and calls propagate_attributes(session_id=...)
    # so every child span automatically carries the session ID

    with tracer.agent_span("DataLoaderAgent"):
        ...  # creates a child span

    # FraudAnalyzerAgent uses get_callback_handler() inside LLM calls
    # CallbackHandler() auto-attaches to the current OTel span
```

**Graceful degradation:** If `LANGFUSE_PUBLIC_KEY` or `LANGFUSE_SECRET_KEY` are absent, all tracing is silently skipped and the pipeline runs normally.

---

## Setup & Usage

### Prerequisites

- Python 3.10+
- OpenRouter API key
- Langfuse credentials from the challenge portal

### Installation

```bash
# Clone / navigate to project
cd /path/to/FraudDetection

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate       # macOS / Linux
# venv\Scripts\activate        # Windows

# Install dependencies
pip install -r solution/requirements.txt

# Configure credentials
cp .env.example .env
# Edit .env and fill in all values
```

### `.env` template

```env
OPENROUTER_API_KEY=sk-or-...
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://challenges.reply.com/langfuse
TEAM_NAME=your-team-name
DATA_FOLDER=The Truman Show_train
```

### Running the pipeline

```bash
# Run on the dataset configured in .env
cd solution && python3 main.py

# Override dataset via environment variable
DATA_FOLDER="Brave New World_train" python3 solution/main.py

# Run on evaluation set
DATA_FOLDER="The Truman Show_eval" python3 solution/main.py
```

**Output:** `output/predictions_<DATA_FOLDER>.txt` — one fraud transaction ID per line, sorted.

**Console output example:**
```
============================================================
Fraud Detection Pipeline
Session ID : myteam-01KKHDPZ0BDRY4A74GHZ121BVB
Dataset    : The Truman Show_train
Model      : meta-llama/llama-3.1-8b-instruct
============================================================

[DataLoaderAgent] starting...
[DataLoaderAgent] done.
  Loaded 500 transactions, 50 users

[FeatureEngineerAgent] starting...
[FeatureEngineerAgent] done.
  Feature engineering complete for 500 transactions

[FraudAnalyzerAgent] starting...
  [FraudAnalyzer] LLM batch 1: 18 transactions
[FraudAnalyzerAgent] done.
  Rule-based: 482 | LLM: 18 | Fallback: 0

[OutputWriterAgent] starting...
[OutputWriterAgent] done.

Pipeline completed in 4.31s
Output: /path/to/output/predictions_The Truman Show_train.txt
```

---

## Configuration Reference

All settings live in `solution/config.py` and are sourced from `.env` via `python-dotenv`.

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENROUTER_API_KEY` | — | OpenRouter API key |
| `LANGFUSE_PUBLIC_KEY` | — | Langfuse public key |
| `LANGFUSE_SECRET_KEY` | — | Langfuse secret key |
| `LANGFUSE_HOST` | `https://challenges.reply.com/langfuse` | Langfuse server |
| `TEAM_NAME` | `"team"` | Used in session ID prefix |
| `DATA_FOLDER` | `"The Truman Show_train"` | Dataset folder name |
| `MODEL_ID` | `meta-llama/llama-3.1-8b-instruct` | LLM model via OpenRouter |
| `BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter endpoint |
| `TEMPERATURE` | `0.1` | LLM sampling temperature |
| `MAX_TOKENS` | `4000` | Max LLM response tokens (must be ≥ 4000 for batches) |
| `CONFIDENT_SAFE_THRESHOLD` | `22` | Scores ≤ this → label=0, no LLM |
| `CONFIDENT_FRAUD_THRESHOLD` | `40` | Scores ≥ this → label=1, no LLM |
| `FALLBACK_THRESHOLD` | `31.0` | Midpoint used when LLM fails |
| `LLM_BATCH_SIZE` | `25` | Max transactions per LLM call |

---

## Project Structure

```
FraudDetection/
├── .env                          # Credentials (gitignored)
├── .env.example                  # Template
├── CLAUDE.md                     # AI assistant instructions
├── README.md                     # This file
│
├── solution/
│   ├── config.py                 # All configuration and thresholds
│   ├── main.py                   # Pipeline orchestrator
│   ├── requirements.txt          # Python dependencies
│   │
│   ├── agents/
│   │   ├── data_loader.py        # Agent 1: load & link 5 data sources
│   │   ├── feature_engineer.py   # Agent 2: rule-based risk scoring
│   │   ├── fraud_analyzer.py     # Agent 3: LLM classification (token-optimised)
│   │   └── output_writer.py      # Agent 4: write fraud IDs to file
│   │
│   └── utils/
│       └── langfuse_tracker.py   # Langfuse v4 OTel observability
│
├── data/
│   ├── training/
│   │   ├── The Truman Show_train/public/
│   │   ├── Brave New World_train/public/
│   │   └── Deus Ex_train/public/
│   └── evaluation/
│       ├── The Truman Show_eval/public/
│       ├── Brave New World_eval/public/
│       └── Deus Ex_eval/public/
│
└── output/
    └── predictions_<DATASET>.txt  # One fraud transaction ID per line
```
