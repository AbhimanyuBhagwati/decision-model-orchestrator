"""Settings. Every value can be overridden with an environment variable of the same name."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "shop.db"
DOCS_DIR = ROOT / "data" / "docs"
CACHE_DIR = ROOT / ".cache"

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

# The decision model: small and fast, it only picks the route.
ROUTER_MODEL = os.environ.get("ROUTER_MODEL", "qwen3:4b-instruct")
# The worker model: writes SQL, answers from documents, rewrites follow-up questions.
# Default is the same small model as the router: on a 36 GB Mac a 22 GB worker and the router cannot stay
# loaded together, and Ollama then reloads a model on every step (measured: about 30 s per swap).
WORKER_MODEL = os.environ.get("WORKER_MODEL", "qwen3:4b-instruct")
# Small talk and clarifying questions do not need the big model.
LIGHT_MODEL = os.environ.get("LIGHT_MODEL", "qwen3:4b-instruct")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

# Context window requested from Ollama. Our longest prompt is about 1,500 tokens; a small window keeps memory low.
NUM_CTX = int(os.environ.get("NUM_CTX", "8192"))

# How many earlier messages the decision model and the rewriter get to see.
HISTORY_MESSAGES = int(os.environ.get("HISTORY_MESSAGES", "6"))
RAG_TOP_K = int(os.environ.get("RAG_TOP_K", "4"))
SQL_MAX_ROWS = int(os.environ.get("SQL_MAX_ROWS", "50"))
