from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    api_key: str | None = None
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    vector_backend: str = "sqlite"
    data_dir: Path = Path("data")
    database_path: Path = Path(".support-agent/vectors.sqlite3")
    audit_path: Path = Path(".support-agent/requests.jsonl")
    confidence_threshold: float = 0.25
    input_cost_per_million: float = 0.0
    embedding_cost_per_million: float = 0.0
    output_cost_per_million: float = 0.0

    @classmethod
    def from_env(cls) -> "Settings":
        threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
        if not 0 <= threshold <= 1:
            raise ValueError("CONFIDENCE_THRESHOLD must be between 0 and 1")
        backend = os.getenv("VECTOR_BACKEND", "sqlite").lower()
        if backend not in {"sqlite", "chroma"}:
            raise ValueError("VECTOR_BACKEND must be 'sqlite' or 'chroma'")
        return cls(
            api_key=os.getenv("OPENAI_API_KEY"),
            chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            vector_backend=backend,
            data_dir=Path(os.getenv("SUPPORT_DOCS_DIR", "data")),
            database_path=Path(os.getenv("VECTOR_DB_PATH", ".support-agent/vectors.sqlite3")),
            audit_path=Path(os.getenv("AUDIT_LOG_PATH", ".support-agent/requests.jsonl")),
            confidence_threshold=threshold,
            input_cost_per_million=float(os.getenv("INPUT_COST_PER_MILLION", "0")),
            embedding_cost_per_million=float(os.getenv("EMBEDDING_COST_PER_MILLION", "0")),
            output_cost_per_million=float(os.getenv("OUTPUT_COST_PER_MILLION", "0")),
        )
