# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Multi-agent fraud detection pipeline for the Reply Challenge. Binary classification per transaction: 0=legitimate, 1=fraud. Built to minimize LLM token usage while maintaining accuracy.

**Scoring:** Detection Accuracy 30% · Economic Impact 30% · Agentic Efficiency 40%

## Commands

```bash
# Activate venv
source venv/bin/activate

# Install dependencies
pip install -r solution/requirements.txt

# Run pipeline
cd solution && python3 main.py

# Run on a specific dataset
DATA_FOLDER="Brave New World_train" python3 solution/main.py
```

Output: `output/predictions_<DATA_FOLDER>.txt`

## Environment Setup

Copy `.env.example` to `.env` and fill in credentials:
```env
OPENROUTER_API_KEY=...
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://challenges.reply.com/langfuse
TEAM_NAME=your-team-name
DATA_FOLDER=The Truman Show_train
```

## Architecture

4-agent sequential pipeline in `solution/agents/`:

1. **DataLoaderAgent** — loads 5 data sources (transactions.csv, users.json, locations.json, mails.json, sms.json) into `DataBundle` with IBAN and BioTag linkage maps
2. **FeatureEngineerAgent** — computes per-transaction risk score (0–100) using 5 signal categories: amount anomalies, temporal anomalies, geographic anomalies, counterparty anomalies, phishing correlation
3. **FraudAnalyzerAgent** — classifies transactions; skips LLM for confident cases, batched LLM call for ambiguous ones
4. **OutputWriterAgent** — writes fraud Transaction IDs to output file (sorted, one per line)

## Token Optimization

```
Rule score:   0 ─── 20 ──────────── 65 ─── 100
                SAFE    AMBIGUOUS      FRAUD
               label=0  (LLM call)   label=1
```

Thresholds in `solution/config.py`: `CONFIDENT_FRAUD_THRESHOLD=65`, `CONFIDENT_SAFE_THRESHOLD=20`

## Data Sources

Each dataset folder contains a `public/` subdirectory with:
- `transactions.csv` — financial transactions (sender_id, recipient_id, amount, type, timestamp, etc.)
- `users.json` — user profiles (name, salary, job, IBAN, city, description)
- `locations.json` — GPS tracking via `biotag` field
- `mails.json` — email content (linked to users via To: header)
- `sms.json` — SMS messages (linked to users via first-name greeting)

## Known Behaviors

- Langfuse "Context error: No active span" at startup — cosmetic, non-blocking
- Pipeline degrades gracefully when Langfuse credentials are missing
- `MAX_TOKENS` in config.py must be ≥ 4000 for batched LLM calls
