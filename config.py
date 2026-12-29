"""Project settings and environment variables."""
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "gemini-embedding-001"

POLICY_DIR = BASE_DIR / "data" / "policies"
CHROMA_DIR = BASE_DIR / "chroma_db"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
INITIAL_K = 4
RETRY_K = 8


RETENTION_PERIOD = 24 * 60 * 60
CLEANUP_INTERVAL = 10 * 60

SIMILARITY_THRESHOLD = 0.90