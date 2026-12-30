"""
Configuration file for RAG application
Uses TOML configuration via config_loader
"""
from .config_loader import get_config

# Load configuration
_cfg = get_config()

# Milvus Configuration
MILVUS_HOST = _cfg.milvus['host']
MILVUS_PORT = str(_cfg.milvus['port'])
COLLECTION_NAME = _cfg.milvus['collection_name']

# Embedding Configuration
EMBEDDING_MODEL = _cfg.embedding['model']
EMBEDDING_DIMENSION = _cfg.embedding['dimension']

# Ollama Configuration
OLLAMA_BASE_URL = _cfg.ollama['base_url']
OLLAMA_MODEL = _cfg.ollama['model']
OLLAMA_TEMPERATURE = _cfg.ollama['temperature']
OLLAMA_MAX_TOKENS = _cfg.ollama['max_tokens']

# Document Processing Configuration
CHUNK_SIZE = _cfg.document_processing['chunk_size']
CHUNK_OVERLAP = _cfg.document_processing['chunk_overlap']
SUPPORTED_EXTENSIONS = _cfg.document_processing['supported_extensions']

# Retrieval Configuration
TOP_K = _cfg.retrieval['top_k']
SIMILARITY_THRESHOLD = _cfg.retrieval['similarity_threshold']
RERANK_ENABLED = _cfg.retrieval.get('rerank_enabled', False)
RERANK_MODEL = _cfg.retrieval.get('rerank_model', 'cross-encoder/ms-marco-MiniLM-L-6-v2')
RERANK_CANDIDATES = _cfg.retrieval.get('rerank_candidates', 20)
RERANK_THRESHOLD = _cfg.retrieval.get('rerank_threshold', 0.0)

# Guardrails Configuration
_guardrails = _cfg.get_section('guardrails')
GUARDRAILS_ENABLED = _guardrails.get('enabled', True)
GUARDRAILS_MAX_QUERY_CHARS = _guardrails.get('max_query_chars', 1000)
GUARDRAILS_BLOCK_INJECTION = _guardrails.get('block_injection', True)
GUARDRAILS_REDACT_PII = _guardrails.get('redact_pii', True)

# Observability Configuration
_observability = _cfg.get_section('observability')
OBSERVABILITY_TRACE_FILE = _observability.get('trace_file', 'logs/traces.jsonl')

# Gateway Configuration
_gateway = _cfg.get_section('gateway')
GATEWAY_FALLBACK_MODELS = _gateway.get('fallback_models', [])
GATEWAY_TIMEOUT_SECONDS = _gateway.get('request_timeout_seconds', 120)
GATEWAY_DAILY_TOKEN_BUDGET = _gateway.get('daily_token_budget', 0)
GATEWAY_MAX_CONTEXT_TOKENS = _gateway.get('max_context_tokens', 0)

# Semantic Cache Configuration
_cache = _cfg.get_section('cache')
CACHE_ENABLED = _cache.get('enabled', False)
CACHE_SIMILARITY_THRESHOLD = _cache.get('similarity_threshold', 0.95)
CACHE_TTL_SECONDS = _cache.get('ttl_seconds', 3600)
CACHE_MAX_ENTRIES = _cache.get('max_entries', 256)

# Cost Report Configuration
_cost = _cfg.get_section('cost')
COST_INPUT_PER_MILLION = _cost.get('input_per_million', 0.0)
COST_OUTPUT_PER_MILLION = _cost.get('output_per_million', 0.0)

# Application Settings
DATA_DIR = _cfg.paths['data_dir']

# Made with Bob
