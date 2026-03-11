# Multi-Agent Fraud Detection

> Reply Challenge — Sandbox 2026

## Overview

<!-- TODO: fill in after reading the challenge PDF tomorrow -->
<!-- - What is being classified?
- What does label=0 and label=1 mean?
- What is the dataset? -->

Multi-agent pipeline for fraud detection. Binary classification per entity: `0` = legitimate, `1` = fraud.

**Scoring:**
- Detection Accuracy: 30%
- Economic Impact Assessment: 30%
- Agentic Efficiency & Optimization: 40%

---

## Architecture

4-agent sequential pipeline:

```
DataLoaderAgent → FeatureEngineerAgent → FraudAnalyzerAgent → OutputWriterAgent
```

| Agent | Responsibility | LLM? |
|-------|---------------|------|
| DataLoaderAgent | Load dataset files into typed dataclasses | No |
| FeatureEngineerAgent | Compute rule-based fraud score (0–100) per entity | No |
| FraudAnalyzerAgent | Classify entities; skip LLM for confident cases | Only for ambiguous |
| OutputWriterAgent | Write fraud entity IDs to output file | No |

### Token Optimization

```
Rule score:   0 ─── 20 ──────────── 65 ─── 100
                SAFE    AMBIGUOUS      FRAUD
               label=0  (LLM call)   label=1
```

Entities with a confident rule score (≤20 or ≥65) are classified without any LLM call. Only ambiguous entities are sent to the LLM in a single batched request.

---

## Setup

```bash
# Clone / navigate to project
cd /path/to/FraudDetection

# Create and activate venv
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r solution/requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API keys
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENROUTER_API_KEY` | OpenRouter API key |
| `LANGFUSE_PUBLIC_KEY` | Langfuse public key (from challenge) |
| `LANGFUSE_SECRET_KEY` | Langfuse secret key (from challenge) |
| `LANGFUSE_HOST` | `https://challenges.reply.com/langfuse` |
| `TEAM_NAME` | Your team name (used in session IDs) |
| `DATA_FOLDER` | Dataset folder name (searched in `data/training/` then `data/evaluation/`) |

---

## Usage

```bash
# Run on default dataset
cd solution && python3 main.py

# Run on a specific dataset
DATA_FOLDER=public_lev_2 python3 solution/main.py
```

Output: `output/predictions_<DATA_FOLDER>.txt` — one fraud entity ID per line.

---

## Dataset

<!-- TODO: fill in tomorrow after reading challenge PDF -->
<!-- - File formats and structure
- What each field means
- Training vs evaluation split
- Number of entities / transactions -->

| File | Description |
|------|-------------|
| <!-- TODO --> | <!-- TODO --> |

---

## Results

<!-- TODO: fill in after running on evaluation datasets -->

| Dataset | Entities | Flagged | LLM calls | Tokens used | Runtime |
|---------|----------|---------|-----------|-------------|---------|
| — | — | — | — | — | — |

---

## Team

<!-- TODO: add team members and their agent ownership -->

| Member | Agent |
|--------|-------|
| — | DataLoaderAgent |
| — | FeatureEngineerAgent |
| — | FraudAnalyzerAgent |
| — | OutputWriterAgent |
