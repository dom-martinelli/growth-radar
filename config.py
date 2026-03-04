"""
config.py — Central configuration for GrowthRadar.
Copy .env.example to .env and fill in your keys.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── LLM settings ──────────────────────────────────────────────────────────────
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# DSPy will use this model for reasoning
# Options: "openai/gpt-4o", "anthropic/claude-3-5-sonnet-20241022"
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")  # cheap for dev

# Embedding model for RAG (runs locally via sentence-transformers, no API cost)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ── Vector store ──────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "rag", "chroma_db")
CHROMA_COLLECTION  = "growth_evidence"

# ── SMART on FHIR ─────────────────────────────────────────────────────────────
# For the prototype we use HAPI public test server; swap for Epic/Cerner sandbox
FHIR_BASE_URL   = os.getenv("FHIR_BASE_URL", "https://hapi.fhir.org/baseR4")
FHIR_CLIENT_ID  = os.getenv("FHIR_CLIENT_ID", "growth_radar_prototype")
# Set to True to use the real SMART OAuth flow; False = open HAPI server (no auth)
FHIR_USE_SMART  = os.getenv("FHIR_USE_SMART", "false").lower() == "true"

# ── RAG retrieval ─────────────────────────────────────────────────────────────
TOP_K_CHUNKS = 5          # How many evidence chunks to retrieve per query
RECENCY_WEIGHT = 0.3      # Extra weight for documents from last 5 years (0–1)

# ── Growth thresholds (stubbed; replaced by z-score module later) ─────────────
# Height velocity below this (cm/yr) is flagged regardless of reference
LOW_VELOCITY_THRESHOLD_BY_AGE = {
    (2, 4):  5.5,
    (4, 8):  5.0,
    (8, 12): 4.5,
    (12, 18): 3.0,  # puberty complicates this
}

# ── Disorders tracked ─────────────────────────────────────────────────────────
TARGET_DISORDERS = [
    "growth_hormone_deficiency",
    "hypothyroidism",
    "celiac_disease",
    "turner_syndrome",
]
