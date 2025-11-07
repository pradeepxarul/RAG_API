"""
Configuration Management for Enterprise RAG System

Fixed Pydantic v2 Configuration with:
- Extra fields ignored (fixes 'GOOGLE_API_KEY: Extra inputs are not permitted')
- Proper environment variable support
- Production-ready settings
"""

import os
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import ConfigDict
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Settings(BaseSettings):
    """
    Application settings with environment variable support.
    
    KEY FIX: model_config = ConfigDict(extra='ignore') allows unknown env vars
    without throwing errors. This fixes the Pydantic validation error.
    """
    
    model_config = ConfigDict(
        extra='ignore',  # FIX: Ignore unknown env vars instead of raising error
        env_file='.env',
        case_sensitive=True
    )
    
    # ==================== API Settings ====================
    APP_NAME: str = "Enterprise RAG Service"
    APP_VERSION: str = "1.0.0"
    API_PREFIX: str = "/api/v1"
    DEBUG: bool = os.getenv("DEBUG", "False").lower() == "true"
    
    # ==================== Server Settings ====================
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    
    # ==================== LLM Settings ====================
    # API Keys (optional, only required if using that provider)
    GROQ_API_KEY: Optional[str] = os.getenv("GROQ_API_KEY", None)
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY", None)
    GOOGLE_API_KEY: Optional[str] = os.getenv("GOOGLE_API_KEY", None)
    
    # LLM Configuration
    LLM_MODEL: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))
    LLM_TIMEOUT: int = int(os.getenv("LLM_TIMEOUT", "30"))
    
    # ==================== Embedding Settings ====================
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "384"))
    EMBEDDING_BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
    EMBEDDING_NORMALIZE: bool = True
    
    # ==================== Text Chunking Settings ====================
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    
    CHUNK_SEPARATORS: list = [
        "\n\n\n",
        "\n\n",
        "\n",
        ". ",
        "! ",
        "? ",
        "; ",
        ", ",
        " ",
        ""
    ]
    
    # ==================== Retrieval Optimization Settings ====================
    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "5"))
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.3"))
    
    USE_ADAPTIVE_THRESHOLD: bool = True
    ADAPTIVE_THRESHOLD_MIN: float = 0.2
    ADAPTIVE_THRESHOLD_MAX: float = 0.8
    
    # Hybrid retrieval settings
    USE_HYBRID_RETRIEVAL: bool = True  # NEW: Enable hybrid search
    USE_BM25: bool = True  # NEW: Enable BM25 keyword search
    HYBRID_ALPHA: float = 0.5  # NEW: Weight for combining BM25 and vector search
    
    USE_QUERY_EXPANSION: bool = True
    MAX_QUERY_EXPANSIONS: int = 3
    
    USE_RERANKING: bool = True
    USE_METADATA_FILTERING: bool = True
    USE_DEDUPLICATION: bool = True
    
    USE_MULTI_VARIANT_SEARCH: bool = True
    MULTI_VARIANT_TOP_K_MULTIPLIER: float = 2.0
    
    # ==================== Vector Store Settings ====================
    VECTOR_STORE_TYPE: str = os.getenv("VECTOR_STORE_TYPE", "faiss")
    PERSIST_DIRECTORY: str = os.getenv("PERSIST_DIRECTORY", "vectorstore_db")
    
    FAISS_INDEX_TYPE: str = os.getenv("FAISS_INDEX_TYPE", "IndexHNSWFlat")  # HNSW for production
    FAISS_N_CLUSTERS: int = int(os.getenv("FAISS_N_CLUSTERS", "100"))
    FAISS_NPROBE: int = int(os.getenv("FAISS_NPROBE", "10"))
    
    # ==================== File Upload Settings ====================
    UPLOAD_DIRECTORY: str = os.getenv("UPLOAD_DIRECTORY", "uploads")
    MAX_FILE_SIZE: int = int(os.getenv("MAX_FILE_SIZE", str(50 * 1024 * 1024)))
    
    ALLOWED_EXTENSIONS: set = {
        "pdf", "txt", "docx", "csv", "xlsx", "json"
    }
    
    # ==================== Session Settings ====================
    SESSION_EXPIRY_HOURS: int = int(os.getenv("SESSION_EXPIRY_HOURS", "24"))
    
    # ==================== Logging Settings ====================
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.getenv("LOG_FILE", "logs/rag_service.log")
    LOG_FORMAT: str = "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"
    LOG_ROTATION: str = "500 MB"
    LOG_RETENTION: str = "10 days"
    
    # ==================== Performance & Caching ====================
    USE_QUERY_CACHING: bool = True
    QUERY_CACHE_TTL: int = int(os.getenv("QUERY_CACHE_TTL", "3600"))
    
    USE_PARALLEL_PROCESSING: bool = True
    MAX_WORKERS: int = int(os.getenv("MAX_WORKERS", "4"))
    
    # ==================== Monitoring & Metrics ====================
    ENABLE_METRICS: bool = True
    METRICS_PORT: int = int(os.getenv("METRICS_PORT", "8001"))
    
    # ==================== Confidence Settings ====================
    MIN_CONFIDENCE_THRESHOLD: float = 0.3
    LOW_CONFIDENCE_THRESHOLD: float = 0.5


# ==================== Global Settings Instance ====================
settings = Settings()


# ==================== Validation Functions ====================
def validate_settings():
    """Validate critical settings on startup"""
    errors = []
    
    # Validate at least one LLM API key is set
    if not any([settings.GROQ_API_KEY, settings.OPENAI_API_KEY, settings.GOOGLE_API_KEY]):
        errors.append("⚠️ WARNING: No LLM API keys found. At least one is needed:")
        errors.append("   - GROQ_API_KEY (for Groq provider)")
        errors.append("   - OPENAI_API_KEY (for OpenAI provider)")
        errors.append("   - GOOGLE_API_KEY (for Google provider)")
    
    if settings.LLM_PROVIDER == "groq" and not settings.GROQ_API_KEY:
        errors.append("❌ GROQ_API_KEY required for groq provider")
    
    if settings.LLM_PROVIDER == "openai" and not settings.OPENAI_API_KEY:
        errors.append("❌ OPENAI_API_KEY required for openai provider")
    
    if settings.LLM_PROVIDER == "google" and not settings.GOOGLE_API_KEY:
        errors.append("❌ GOOGLE_API_KEY required for google provider")
    
    # Validate chunking parameters
    if settings.CHUNK_SIZE < 100:
        errors.append(f"❌ CHUNK_SIZE too small ({settings.CHUNK_SIZE}), minimum is 100")
    
    if settings.CHUNK_OVERLAP >= settings.CHUNK_SIZE:
        errors.append(f"❌ CHUNK_OVERLAP ({settings.CHUNK_OVERLAP}) must be less than CHUNK_SIZE ({settings.CHUNK_SIZE})")
    
    # Validate similarity thresholds
    if not (0.0 <= settings.SIMILARITY_THRESHOLD <= 1.0):
        errors.append(f"❌ SIMILARITY_THRESHOLD must be between 0 and 1")
    
    # Validate top_k
    if settings.TOP_K_RETRIEVAL < 1 or settings.TOP_K_RETRIEVAL > 50:
        errors.append(f"❌ TOP_K_RETRIEVAL should be between 1 and 50")
    
    if errors:
        # Print warnings but don't fail startup
        for error in errors:
            print(error)
    
    return errors


def create_directories():
    """Create necessary directories"""
    directories = [
        settings.UPLOAD_DIRECTORY,
        settings.PERSIST_DIRECTORY,
        "logs",
        "data"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


# ==================== Initialization ====================
try:
    validate_settings()
    create_directories()
except Exception as e:
    import sys
    print(f"❌ Configuration Error: {e}", file=sys.stderr)
    sys.exit(1)


# ==================== CLI Configuration Display ====================
if __name__ == "__main__":
    """Display current configuration"""
    print("=" * 80)
    print("ENTERPRISE RAG SERVICE - CONFIGURATION")
    print("=" * 80)
    
    print(f"\n✅ API Settings:")
    print(f"   APP_NAME: {settings.APP_NAME}")
    print(f"   VERSION: {settings.APP_VERSION}")
    
    print(f"\n✅ Server:")
    print(f"   HOST: {settings.HOST}:{settings.PORT}")
    
    print(f"\n✅ LLM:")
    print(f"   Provider: {settings.LLM_PROVIDER}")
    print(f"   Model: {settings.LLM_MODEL}")
    print(f"   API Key: {'✓ Set' if (settings.GROQ_API_KEY or settings.OPENAI_API_KEY or settings.GOOGLE_API_KEY) else '✗ Not set'}")
    
    print(f"\n✅ Embeddings:")
    print(f"   Model: {settings.EMBEDDING_MODEL}")
    print(f"   Dimension: {settings.EMBEDDING_DIMENSION}")
    
    print(f"\n✅ Chunking:")
    print(f"   Size: {settings.CHUNK_SIZE}")
    print(f"   Overlap: {settings.CHUNK_OVERLAP}")
    
    print(f"\n✅ Retrieval:")
    print(f"   Hybrid Search: {settings.USE_HYBRID_RETRIEVAL}")
    print(f"   BM25 Enabled: {settings.USE_BM25}")
    print(f"   Top-K: {settings.TOP_K_RETRIEVAL}")
    print(f"   Reranking: {settings.USE_RERANKING}")
    
    print(f"\n✅ Storage:")
    print(f"   Type: {settings.VECTOR_STORE_TYPE}")
    print(f"   Index Type: {settings.FAISS_INDEX_TYPE}")
    print(f"   Directory: {settings.PERSIST_DIRECTORY}")
    
    print("\n" + "=" * 80)
    print("✅ Configuration validated successfully")
    print("=" * 80)