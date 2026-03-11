import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── API ──────────────────────────────────────────────────────────────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://challenges.reply.com/langfuse")
TEAM_NAME = os.getenv("TEAM_NAME", "team")

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL_ID = "gpt-4o-mini"          # TODO: swap to preferred model
BASE_URL = "https://openrouter.ai/api/v1"
TEMPERATURE = 0.1
MAX_TOKENS = 1000                  # TODO: increase if using reasoning model

# ── Token optimization thresholds ────────────────────────────────────────────
# rule_score >= this → label=1 without LLM
CONFIDENT_FRAUD_THRESHOLD = 65
# rule_score <= this → label=0 without LLM
CONFIDENT_SAFE_THRESHOLD = 20

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent
DATA_FOLDER = os.getenv("DATA_FOLDER", "public_lev_1")

def _resolve_data_dir(folder: str) -> Path:
    """Search training/ then evaluation/ for the given folder name."""
    for subdir in ("training", "evaluation"):
        candidate = ROOT_DIR / "data" / subdir / folder
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Dataset folder '{folder}' not found in data/training or data/evaluation")

TRAIN_DIR = ROOT_DIR / "data" / "training" / "public_lev_1"
EVAL_DIR = _resolve_data_dir(DATA_FOLDER)
OUTPUT_DIR = ROOT_DIR / "output"

# ── Fraud signals ─────────────────────────────────────────────────────────────
# TODO: populate with signal types from actual dataset
FRAUD_SIGNAL_TYPES: set[str] = set()
