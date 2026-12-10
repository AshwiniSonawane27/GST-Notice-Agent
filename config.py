"""Central configuration, read from environment variables / .env file."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # "ollama" = free, runs locally;  "openai" = any OpenAI-compatible server (vLLM, Groq);
    # "anthropic" = Claude API (paid)
    provider: str = os.getenv("LLM_PROVIDER", "ollama")
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5vl:7b")
    ollama_ctx: int = int(os.getenv("OLLAMA_CTX", "16384"))
    ollama_timeout: int = int(os.getenv("OLLAMA_TIMEOUT", "900"))
    ollama_max_pages: int = int(os.getenv("OLLAMA_MAX_PAGES", "4"))
    ollama_dpi: int = int(os.getenv("OLLAMA_DPI", "110"))
    # "scanned" = send page images only for pages without a text layer (fast); "always" = every page
    ollama_send_images: str = os.getenv("OLLAMA_SEND_IMAGES", "scanned").lower()
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    model: str = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    chroma_path: str = os.getenv("CHROMA_PATH", "./data/chroma")
    chunk_chars: int = int(os.getenv("CHUNK_CHARS", "1800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    # Warn when the newest law text in the knowledge base is older than this many days
    stale_after_days: int = int(os.getenv("STALE_AFTER_DAYS", "180"))

    # ---- OpenAI-compatible servers: vLLM on Kaggle, Groq, LM Studio, llama.cpp server ...
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "not-needed")
    openai_model: str = os.getenv("OPENAI_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct-AWQ")
    openai_vision: bool = os.getenv("OPENAI_VISION", "1") == "1"  # 0 for text-only models

    # ---- Retrieval
    hybrid_search: bool = os.getenv("HYBRID_SEARCH", "1") == "1"      # BM25 + vectors (RRF)
    rerank: bool = os.getenv("RERANK", "1") == "1"                    # cross-encoder reranking
    rerank_model: str = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
    rerank_candidates: int = int(os.getenv("RERANK_CANDIDATES", "24"))

    # ---- Agent behaviour
    # fast     = one pass, deterministic checks only
    # balanced = LLM judge + one revision only when the deterministic checks find a problem
    # thorough = query planning for questions, LLM judge on every answer/position, revision
    agent_mode: str = os.getenv("AGENT_MODE", "balanced").lower()
    max_revisions: int = int(os.getenv("MAX_REVISIONS", "1"))
    use_langgraph: bool = os.getenv("USE_LANGGRAPH", "1") == "1"
    use_memory: bool = os.getenv("USE_MEMORY", "1") == "1"            # CA-approved past cases

    # ---- Notice reading (multimodal): auto | images | ocr | both
    notice_read_mode: str = os.getenv("NOTICE_READ_MODE", "auto").lower()

    # ---- Privacy: mask GSTIN/PAN/phone/e-mail before sending text to a remote model server
    redact_remote: bool = os.getenv("REDACT_REMOTE", "1") == "1"

    # ---- Observability
    trace_dir: str = os.getenv("TRACE_DIR", "./data/traces")
    data_dir: str = os.getenv("DATA_DIR", "./data")


settings = Settings()
