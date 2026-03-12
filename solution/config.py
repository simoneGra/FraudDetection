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
MODEL_ID = "gpt-4o-mini"
BASE_URL = "https://openrouter.ai/api/v1"
TEMPERATURE = 0.1
MAX_TOKENS = 4000

# ── Token optimization thresholds ────────────────────────────────────────────
CONFIDENT_FRAUD_THRESHOLD = 65
CONFIDENT_SAFE_THRESHOLD = 20
FALLBACK_THRESHOLD = (CONFIDENT_SAFE_THRESHOLD + CONFIDENT_FRAUD_THRESHOLD) / 2
LLM_BATCH_SIZE = 15

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent
DATA_FOLDER = os.getenv("DATA_FOLDER", "The Truman Show_train")

def resolve_data_dir(folder: str) -> Path:
    """Search training/ then evaluation/ for the given folder name.
    Returns the public/ subdirectory containing the actual data files."""
    for subdir in ("training", "evaluation"):
        candidate = ROOT_DIR / "data" / subdir / folder / "public"
        if candidate.exists():
            return candidate
    for subdir in ("training", "evaluation"):
        candidate = ROOT_DIR / "data" / subdir / folder
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Dataset folder '{folder}' not found in data/training or data/evaluation")

DATA_DIR = resolve_data_dir(DATA_FOLDER)
OUTPUT_DIR = ROOT_DIR / "output"
