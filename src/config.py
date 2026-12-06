
"""
Central configuration for RecallBot V25.

Domain: E-commerce orders and returns
Twist: Hinglish / code-mixed input
Context window: 4096 tokens
Short-term memory: Last 3 conversation turns
"""

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Project directories
DATA_DIR = PROJECT_ROOT / "data"
KB_DIR = DATA_DIR / "kb"
DB_DIR = PROJECT_ROOT / "db"
INDEX_DIR = PROJECT_ROOT / "index"
MEMORY_DIR = PROJECT_ROOT / "memory"
LOG_DIR = PROJECT_ROOT / "logs"
RESULTS_DIR = PROJECT_ROOT / "results"
SKILLS_DIR = PROJECT_ROOT / "skills"

# Project identity
PROJECT_NAME = "RecallBot"
VARIANT = "V25"
DOMAIN = "E-commerce orders and returns"

# Assignment-specific settings
CONTEXT_WINDOW = 4096
SHORT_TERM_K = 3
# Reserve tokens for the provider's chat framing and small tokenizer-accounting
# differences. The prompt itself is counted locally with the model tokenizer.
CONTEXT_OVERHEAD_MARGIN = 64
DAILY_USERS = 5000

# Retrieval configuration

EMBEDDING_PROVIDER = "gemini"

EMBEDDING_MODEL = "gemini-embedding-001"

# Gemini embedding output dimensions
EMBEDDING_DIMENSIONS = 768

# Number of texts sent per API request
EMBEDDING_BATCH_SIZE = 32

# Preserve existing chunking experiments
CHUNK_SIZES = [128, 512]

CHUNK_OVERLAP = 0.15

# Retrieval fusion setting
RRF_K = 60

# Application database
DATABASE_PATH = DB_DIR / "recallbot.db"

# Log file
CALL_LOG_PATH = LOG_DIR / "calls.jsonl"

# Memory files
SEMANTIC_MEMORY_PATH = MEMORY_DIR / "semantic_memory.json"
EPISODIC_MEMORY_PATH = MEMORY_DIR / "episodic_memory.jsonl"
REFLECTION_PATH = MEMORY_DIR / "session_reflection.json"

# Supported evaluation configurations
CONFIGURATIONS = [
    "full",
    "trim",
    "summary",
    "no_rag",
    "hybrid",
    "hybrid_sem",
    "hybrid_mem"
]


def create_project_directories():
    """Create required directories if they do not exist."""

    directories = [
        DATA_DIR, KB_DIR, DB_DIR, INDEX_DIR,
        MEMORY_DIR, LOG_DIR, RESULTS_DIR, SKILLS_DIR
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    create_project_directories()
    print("RecallBot configuration loaded successfully.")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Context window: {CONTEXT_WINDOW}")
    print(f"Short-term memory: {SHORT_TERM_K} turns")
