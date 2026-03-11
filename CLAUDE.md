# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Multi-agent fraud detection pipeline for the Reply Challenge. Binary classification per entity: 0=legitimate, 1=fraud. Built to minimize LLM token usage while maintaining accuracy.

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
DATA_FOLDER=public_lev_2 python3 solution/main.py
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
DATA_FOLDER=public_lev_1_ev
```

## Architecture

4-agent sequential pipeline in `solution/agents/`:

1. **DataLoaderAgent** — loads dataset files into `DataBundle`
2. **FeatureEngineerAgent** — computes per-entity risk score (0–100) and features
3. **FraudAnalyzerAgent** — classifies entities; skips LLM for confident cases, one batched LLM call for ambiguous ones
4. **OutputWriterAgent** — writes fraud entity IDs to output file (sorted, one per line)

## Token Optimization

```
Rule score:   0 ─── 20 ──────────── 65 ─── 100
                SAFE    AMBIGUOUS      FRAUD
               label=0  (LLM call)   label=1
```

Thresholds in `solution/config.py`: `CONFIDENT_FRAUD_THRESHOLD=65`, `CONFIDENT_SAFE_THRESHOLD=20`

## What to implement when dataset arrives

1. `agents/data_loader.py` — fill `TransactionRecord` fields, implement `_load_transactions()`
2. `agents/feature_engineer.py` — add computed fields to `EntityFeatures`, implement `_compute_risk_score()`
3. `agents/fraud_analyzer.py` — rewrite `SYSTEM_PROMPT` and `_build_minimal_prompt()` with real signals
4. `agents/output_writer.py` — confirm output format matches challenge spec

## Known Behaviors

- Langfuse "Context error: No active span" at startup — cosmetic, non-blocking
- `MAX_TOKENS` in config.py must be ≥ 4000 if using a reasoning model (e.g. stepfun)
