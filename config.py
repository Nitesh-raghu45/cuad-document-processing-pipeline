"""
Configuration for the CUAD Document Processing Pipeline.

Central place for all constants, paths, and model settings.
"""

import os
from pathlib import Path

# ─── Project Paths ───────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CONTRACTS_DIR = DATA_DIR / "contracts"
OUTPUT_DIR = BASE_DIR / "output"
EMBEDDINGS_DIR = OUTPUT_DIR / "embeddings"

# Ensure directories exist
CONTRACTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Dataset Settings ────────────────────────────────────────────────────────
NUM_CONTRACTS = 50  # Number of contracts to process (as specified in assignment)

CUAD_DATASET_URL = (
    "https://github.com/TheAtticusProject/cuad/archive/refs/heads/main.zip"
)

# ─── LLM Settings (Groq) ─────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "llama-3.3-70b-versatile"  # Best for complex legal analysis

# Token / chunk settings
MAX_CHUNK_CHARS = 25000  # Max characters per chunk sent to LLM
CHUNK_OVERLAP_CHARS = 500  # Overlap between chunks to preserve context

# ─── Embedding Settings (Bonus) ──────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Lightweight, fast, good quality
EMBEDDING_DIMENSION = 384  # Dimension for all-MiniLM-L6-v2
SEMANTIC_SEARCH_TOP_K = 5  # Number of results for semantic search

# ─── Output Settings ─────────────────────────────────────────────────────────
OUTPUT_CSV_PATH = OUTPUT_DIR / "results.csv"
OUTPUT_JSON_PATH = OUTPUT_DIR / "results.json"

# ─── API Rate Limiting ───────────────────────────────────────────────────────
API_RETRY_ATTEMPTS = 3
API_RETRY_WAIT_SECONDS = 5
API_CALLS_PER_MINUTE = 30  # Groq free tier: 30 requests/min
