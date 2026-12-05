"""Offline suite guard: never write real metrics or call network providers."""

import os

os.environ["METRICS_ENABLED"] = "false"
os.environ["AUDIT_LOG_ENABLED"] = "false"
os.environ.setdefault("METRICS_RETENTION_DAYS", "90")
os.environ.setdefault("EMBEDDING_MODEL", "nvidia/test-embed")
os.environ.setdefault("CHAT_MODEL", "@cf/test/chat-model")
os.environ.setdefault("RERANK_BASE_URL", "https://ai.api.nvidia.com/v1/retrieval")
os.environ.setdefault("CHAT_TEMPERATURE", "0.1")
os.environ.setdefault("CHAT_MAX_TOKENS", "2048")
os.environ.setdefault("RAG_LANGUAGE", "pt")
os.environ.setdefault("BM25_STOPWORDS", "auto")
os.environ.setdefault("RERANK_TOP_N", "5")
os.environ.setdefault("RERANK_SCORE_THRESHOLD", "-1.0")
os.environ.setdefault("HYBRID_SEARCH_K", "10")
os.environ.setdefault("RRF_K", "60")
os.environ.setdefault("CHUNK_SIZE", "800")
os.environ.setdefault("CHUNK_OVERLAP", "100")
os.environ.setdefault("CACHE_ENABLED", "true")
os.environ.setdefault("CACHE_DISTANCE_THRESHOLD", "0.70")
os.environ.setdefault("CACHE_TTL_SECONDS", "3600")
os.environ.setdefault("CACHE_CLEANUP_INTERVAL", "30")
os.environ.setdefault("CACHE_FLUSH_BATCH_SIZE", "10")
os.environ.setdefault("CACHE_FLUSH_INTERVAL", "30")
os.environ.setdefault("CF_ACCOUNT_ID", "test-account-id")
os.environ.setdefault("CF_AI_API_TOKEN", "test-cf-token")
