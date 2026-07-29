"""Configuration loading and validation for the Modular RAG MCP Server."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Repo root & path resolution
# ---------------------------------------------------------------------------
# Anchored to this file's location: <repo>/src/core/settings.py → parents[2]
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

# Default absolute path to settings.yaml
DEFAULT_SETTINGS_PATH: Path = REPO_ROOT / "config" / "settings.yaml"

# Committed template used as a fallback when settings.yaml is absent
EXAMPLE_SETTINGS_PATH: Path = REPO_ROOT / "config" / "settings.example.yaml"

DEFAULT_SUPPORTED_EXTENSIONS: List[str] = [
    ".pdf",
    ".md",
    ".txt",
    ".html",
    ".htm",
    ".docx",
    ".py",
    ".js",
    ".java",
]

_ENV_PLACEHOLDER_PATTERN = re.compile(
    r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}"
)


def _expand_env_placeholders(raw_yaml: str) -> str:
    """Expand ${ENV_NAME} and ${ENV_NAME:-default} placeholders in YAML text."""

    def replace(match: re.Match[str]) -> str:
        env_name = match.group(1)
        default = match.group(2)
        env_value = os.environ.get(env_name)

        if default is not None:
            return env_value if env_value else default
        return env_value if env_value is not None else ""

    return _ENV_PLACEHOLDER_PATTERN.sub(replace, raw_yaml)


def resolve_path(relative: Union[str, Path]) -> Path:
    """Resolve a repo-relative path to an absolute path.

    If *relative* is already absolute it is returned as-is.  Otherwise
    it is resolved against :data:`REPO_ROOT`.

    >>> resolve_path("config/settings.yaml")  # doctest: +SKIP
    PosixPath('/home/user/Modular-RAG-MCP-Server/config/settings.yaml')
    """
    p = Path(relative)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


class SettingsError(ValueError):
    """Raised when settings validation fails."""


def _require_mapping(data: Dict[str, Any], key: str, path: str) -> Dict[str, Any]:
    value = data.get(key)
    if value is None:
        raise SettingsError(f"Missing required field: {path}.{key}")
    if not isinstance(value, dict):
        raise SettingsError(f"Expected mapping for field: {path}.{key}")
    return value


def _require_value(data: Dict[str, Any], key: str, path: str) -> Any:
    if key not in data or data.get(key) is None:
        raise SettingsError(f"Missing required field: {path}.{key}")
    return data[key]


def _require_str(data: Dict[str, Any], key: str, path: str) -> str:
    value = _require_value(data, key, path)
    if not isinstance(value, str) or not value.strip():
        raise SettingsError(f"Expected non-empty string for field: {path}.{key}")
    return value


def _require_int(data: Dict[str, Any], key: str, path: str) -> int:
    value = _require_value(data, key, path)
    if not isinstance(value, int):
        raise SettingsError(f"Expected integer for field: {path}.{key}")
    return value


def _require_number(data: Dict[str, Any], key: str, path: str) -> float:
    value = _require_value(data, key, path)
    if not isinstance(value, (int, float)):
        raise SettingsError(f"Expected number for field: {path}.{key}")
    return float(value)


def _require_bool(data: Dict[str, Any], key: str, path: str) -> bool:
    value = _require_value(data, key, path)
    if not isinstance(value, bool):
        raise SettingsError(f"Expected boolean for field: {path}.{key}")
    return value


def _require_list(data: Dict[str, Any], key: str, path: str) -> List[Any]:
    value = _require_value(data, key, path)
    if not isinstance(value, list):
        raise SettingsError(f"Expected list for field: {path}.{key}")
    return value


def _optional_positive_int(data: Dict[str, Any], key: str, path: str) -> Optional[int]:
    if key not in data or data.get(key) is None:
        return None
    value = data.get(key)
    if not isinstance(value, int) or value <= 0:
        raise SettingsError(f"Expected positive integer for field: {path}.{key}")
    return value


def _normalise_extensions(value: Any, path: str) -> List[str]:
    if value is None:
        return DEFAULT_SUPPORTED_EXTENSIONS.copy()
    if not isinstance(value, list):
        raise SettingsError(f"Expected list for field: {path}")

    extensions: List[str] = []
    for item in value:
        extension = str(item).strip().lower()
        if not extension:
            continue
        if not extension.startswith("."):
            extension = f".{extension}"
        if extension not in extensions:
            extensions.append(extension)

    return extensions or DEFAULT_SUPPORTED_EXTENSIONS.copy()


def _optional_mapping(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _int_or_default(value: Any, default: int, minimum: int = 0) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, parsed)


def _float_or_default(value: Any, default: float, minimum: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, parsed)


def _parse_free_tier_expiry(value: Any, path: str) -> datetime:
    if isinstance(value, datetime):
        expires_at = value
    elif isinstance(value, str):
        try:
            expires_at = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise SettingsError(f"Expected ISO 8601 datetime for field: {path}") from error
    else:
        raise SettingsError(f"Expected ISO 8601 datetime for field: {path}")

    if expires_at.tzinfo is None or expires_at.utcoffset() is None:
        raise SettingsError(f"Expected timezone-aware datetime for field: {path}")
    return expires_at


def _parse_free_tier_capability(
    value: Any,
    capability: str,
) -> FreeTierCapabilitySettings:
    path = f"bailian_free_tier.capabilities.{capability}"
    if value is None:
        return FreeTierCapabilitySettings()
    if not isinstance(value, list):
        raise SettingsError(f"Expected list for field: {path}")

    models: list[FreeTierModelSettings] = []
    seen_models: set[str] = set()
    for index, item in enumerate(value):
        item_path = f"{path}[{index}]"
        if not isinstance(item, dict):
            raise SettingsError(f"Expected mapping for field: {item_path}")

        model = item.get("model")
        if not isinstance(model, str) or not model.strip():
            raise SettingsError(f"Expected non-empty string for field: {item_path}.model")
        model = model.strip()
        if model in seen_models:
            raise SettingsError(f"Found duplicate model in {path}: {model}")
        seen_models.add(model)

        confirmed = item.get("confirmed_free_tier_only", False)
        if not isinstance(confirmed, bool):
            raise SettingsError(
                f"Expected boolean for field: {item_path}.confirmed_free_tier_only"
            )

        dimensions = item.get("dimensions")
        if dimensions is not None and (
            not isinstance(dimensions, int)
            or isinstance(dimensions, bool)
            or dimensions <= 0
        ):
            raise SettingsError(
                f"Expected positive integer for field: {item_path}.dimensions"
            )

        models.append(
            FreeTierModelSettings(
                model=model,
                expires_at=_parse_free_tier_expiry(
                    item.get("expires_at"),
                    f"{item_path}.expires_at",
                ),
                confirmed_free_tier_only=confirmed,
                dimensions=dimensions,
            )
        )

    return FreeTierCapabilitySettings(models=tuple(models))


def _parse_bailian_free_tier(value: Any) -> BailianFreeTierSettings:
    if value is None:
        return BailianFreeTierSettings()
    if not isinstance(value, dict):
        raise SettingsError("Expected mapping for field: bailian_free_tier")

    enabled = value.get("enabled", False)
    strict = value.get("strict", True)
    if not isinstance(enabled, bool):
        raise SettingsError("Expected boolean for field: bailian_free_tier.enabled")
    if not isinstance(strict, bool):
        raise SettingsError("Expected boolean for field: bailian_free_tier.strict")

    capabilities = value.get("capabilities", {})
    if not isinstance(capabilities, dict):
        raise SettingsError("Expected mapping for field: bailian_free_tier.capabilities")

    base_url = value.get(
        "base_url",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    if not isinstance(base_url, str) or not base_url.strip():
        raise SettingsError("Expected non-empty string for field: bailian_free_tier.base_url")

    exhausted_state_path = value.get(
        "exhausted_state_path",
        "./data/db/bailian_free_tier_state.json",
    )
    if not isinstance(exhausted_state_path, str) or not exhausted_state_path.strip():
        raise SettingsError(
            "Expected non-empty string for field: bailian_free_tier.exhausted_state_path"
        )

    api_key = value.get("api_key")
    if api_key is not None and not isinstance(api_key, str):
        raise SettingsError("Expected string for field: bailian_free_tier.api_key")

    return BailianFreeTierSettings(
        enabled=enabled,
        strict=strict,
        base_url=base_url.strip(),
        api_key=api_key.strip() if api_key and api_key.strip() else None,
        exhausted_state_path=exhausted_state_path.strip(),
        text_generation=_parse_free_tier_capability(
            capabilities.get("text_generation"),
            "text_generation",
        ),
        ocr=_parse_free_tier_capability(capabilities.get("ocr"), "ocr"),
        text_embedding=_parse_free_tier_capability(
            capabilities.get("text_embedding"),
            "text_embedding",
        ),
    )


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str
    temperature: float
    max_tokens: int
    extra_body: Optional[Dict[str, Any]] = None
    # Azure/OpenAI-specific optional fields
    api_key: Optional[str] = None
    api_version: Optional[str] = None
    azure_endpoint: Optional[str] = None
    deployment_name: Optional[str] = None
    # Ollama-specific optional fields
    base_url: Optional[str] = None


@dataclass(frozen=True)
class EmbeddingSettings:
    provider: str
    model: str
    dimensions: int
    max_batch_size: Optional[int] = None
    # Azure-specific optional fields
    api_key: Optional[str] = None
    api_version: Optional[str] = None
    azure_endpoint: Optional[str] = None
    deployment_name: Optional[str] = None
    # Ollama-specific optional fields
    base_url: Optional[str] = None


@dataclass(frozen=True)
class FreeTierModelSettings:
    model: str
    expires_at: datetime
    confirmed_free_tier_only: bool = False
    dimensions: int | None = None


@dataclass(frozen=True)
class FreeTierCapabilitySettings:
    models: tuple[FreeTierModelSettings, ...] = ()


@dataclass(frozen=True)
class BailianFreeTierSettings:
    enabled: bool = False
    strict: bool = True
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key: str | None = None
    exhausted_state_path: str = "./data/db/bailian_free_tier_state.json"
    text_generation: FreeTierCapabilitySettings = field(
        default_factory=FreeTierCapabilitySettings
    )
    ocr: FreeTierCapabilitySettings = field(default_factory=FreeTierCapabilitySettings)
    text_embedding: FreeTierCapabilitySettings = field(
        default_factory=FreeTierCapabilitySettings
    )


@dataclass(frozen=True)
class VisionEmbeddingSettings:
    """Joint text-image embedding configuration."""

    enabled: bool = False
    provider: str = "none"
    model: str = "multimodal-embedding-v1"
    dimensions: int = 1024
    batch_size: int = 8
    timeout_seconds: float = 30.0
    max_retries: int = 2
    retrieval_top_k: int = 20
    retrieval_weight: float = 0.5
    max_image_bytes: int = 3 * 1024 * 1024
    base_url: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/embeddings/"
        "multimodal-embedding/multimodal-embedding"
    )
    api_key: Optional[str] = None
    device: str = "cpu"
    cache_enabled: bool = True
    cache_path: str = "./data/db/vision_embedding_cache.db"


@dataclass(frozen=True)
class PageRetrievalSettings:
    """Page screenshot late-interaction retrieval configuration."""

    enabled: bool = False
    provider: str = "colpali"
    model: str = "vidore/colqwen2.5-v0.2"
    device: str = "cpu"
    dtype: str = "auto"
    dpi: int = 150
    batch_size: int = 1
    top_k: int = 5
    max_pages: int = 1000
    storage_path: str = "./data/db/lancedb"
    page_image_dir: str = "./data/db/page_images"


@dataclass(frozen=True)
class VideoIngestionSettings:
    """Video keyframe and timestamped ASR ingestion configuration."""

    enabled: bool = False
    frame_interval_seconds: float = 10.0
    asr_model: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    max_duration_minutes: float = 60.0
    output_dir: str = "./data/db/video_frames"


@dataclass(frozen=True)
class VectorStoreSettings:
    provider: str
    persist_directory: str
    collection_name: str
    qdrant: Dict[str, Any] = field(default_factory=dict)
    opensearch: Dict[str, Any] = field(default_factory=dict)
    pgvector: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FTS5Settings:
    db_path: str = "./data/db/sparse_fts5.db"
    tokenizer: str = "unicode61"
    match_mode: str = "or"
    busy_timeout_ms: int = 10000
    max_retries: int = 3


@dataclass(frozen=True)
class RetrievalSettings:
    dense_top_k: int
    sparse_top_k: int
    fusion_top_k: int
    rrf_k: int
    sparse_backend: str = "sqlite_fts5"
    fts5: FTS5Settings = field(default_factory=FTS5Settings)
    query_rewrite: Dict[str, Any] = field(default_factory=dict)
    tokenizer: Dict[str, Any] = field(default_factory=dict)
    boosting: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RerankSettings:
    enabled: bool
    provider: str
    model: str
    top_k: int
    candidate_top_k: int = 20
    output_top_k: int = 5
    timeout_seconds: float = 30.0
    fallback_on_timeout: bool = True
    api_key: Optional[str] = None
    endpoint: Optional[str] = None
    api_format: str = "dashscope"
    instruct: Optional[str] = None
    return_documents: bool = True
    fallback_on_error: bool = True
    retry: Dict[str, Any] = field(default_factory=dict)
    cost_limit: Dict[str, Any] = field(default_factory=dict)
    circuit_breaker: Dict[str, Any] = field(default_factory=dict)
    provider_switching: Dict[str, Any] = field(default_factory=dict)
    # Flattened aliases keep CoreReranker configuration access simple.
    retry_enabled: bool = False
    max_attempts: int = 1
    backoff_seconds: float = 0.5
    cost_limit_enabled: bool = False
    max_candidates_per_query: int = 50
    max_estimated_cost_per_query: float = 0.05
    estimated_cost_per_candidate: float = 0.001
    circuit_breaker_enabled: bool = False
    failure_threshold: int = 5
    reset_after_seconds: float = 60.0
    provider_switching_enabled: bool = False


@dataclass(frozen=True)
class EvaluationSettings:
    enabled: bool
    provider: str
    metrics: List[str]


@dataclass(frozen=True)
class RedactionSettings:
    enabled: bool = True
    max_text_length: int = 256
    hash_user_id: bool = True


@dataclass(frozen=True)
class TraceSettings:
    include_chunk_text: bool = False
    include_prompt: bool = False
    sampling_rate: float = 1.0


@dataclass(frozen=True)
class RetentionSettings:
    max_days: int = 30
    max_file_size_mb: int = 100
    rotation_count: int = 5


@dataclass(frozen=True)
class JWTSettings:
    issuer: str = ""
    audience: str = ""
    secret: str = ""


@dataclass(frozen=True)
class ACLSettings:
    enabled: bool = True


@dataclass(frozen=True)
class SecuritySettings:
    enabled: bool = True
    mode: str = "local-dev"
    require_tenant: bool = False
    require_authentication: bool = False
    default_local_tenant: str = "local"
    default_local_user: str = "local-user"
    jwt: JWTSettings = field(default_factory=JWTSettings)
    acl: ACLSettings = field(default_factory=ACLSettings)


@dataclass(frozen=True)
class APIRateLimitRule:
    requests: int = 120
    window_seconds: int = 60


@dataclass(frozen=True)
class APIRateLimitSettings:
    enabled: bool = True
    backend: str = "memory"
    tenant: APIRateLimitRule = field(default_factory=APIRateLimitRule)
    user: APIRateLimitRule = field(
        default_factory=lambda: APIRateLimitRule(requests=60, window_seconds=60)
    )


@dataclass(frozen=True)
class APILimitsSettings:
    max_request_body_bytes: int = 10 * 1024 * 1024


@dataclass(frozen=True)
class APITimeoutSettings:
    query_seconds: float = 30.0
    retrieval_seconds: float = 8.0
    rerank_seconds: float = 10.0
    llm_seconds: float = 20.0
    ingestion_seconds: float = 300.0


@dataclass(frozen=True)
class APIAuthSettings:
    mode: str = "local-dev"
    allow_local_dev_without_auth: bool = True
    algorithm: str = "HS256"
    secret: str = ""
    issuer: str = "rag-api"
    audience: str = "rag-clients"
    leeway_seconds: int = 30


@dataclass(frozen=True)
class APIMCPGatewaySettings:
    enabled: bool = True


@dataclass(frozen=True)
class APISettings:
    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 8000
    environment: str = "development"
    auth: APIAuthSettings = field(default_factory=APIAuthSettings)
    rate_limit: APIRateLimitSettings = field(default_factory=APIRateLimitSettings)
    limits: APILimitsSettings = field(default_factory=APILimitsSettings)
    timeout: APITimeoutSettings = field(default_factory=APITimeoutSettings)
    mcp_gateway: APIMCPGatewaySettings = field(default_factory=APIMCPGatewaySettings)


@dataclass(frozen=True)
class ObservabilitySettings:
    log_level: str
    trace_enabled: bool
    trace_file: str
    structured_logging: bool
    environment: str = "development"
    audit_file: str = "./logs/audit.jsonl"
    operational_file: str = "./logs/operational.jsonl"
    redaction: RedactionSettings = field(default_factory=RedactionSettings)
    trace: TraceSettings = field(default_factory=TraceSettings)
    retention: RetentionSettings = field(default_factory=RetentionSettings)


@dataclass(frozen=True)
class VisionLLMSettings:
    enabled: bool
    provider: str
    model: str
    max_image_size: int
    api_key: Optional[str] = None
    api_version: Optional[str] = None
    azure_endpoint: Optional[str] = None
    deployment_name: Optional[str] = None
    base_url: Optional[str] = None


@dataclass(frozen=True)
class ChunkingSettings:
    strategy: str = "recursive"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    recursive: Dict[str, Any] = field(default_factory=dict)
    markdown_header: Dict[str, Any] = field(default_factory=dict)
    semantic: Dict[str, Any] = field(default_factory=dict)
    parent_child: Dict[str, Any] = field(default_factory=dict)
    sliding_window: Dict[str, Any] = field(default_factory=dict)
    section_aware: Dict[str, Any] = field(default_factory=dict)
    table_aware: Dict[str, Any] = field(default_factory=dict)
    code_aware: Dict[str, Any] = field(default_factory=dict)
    parent_child_retrieval: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    quality: Dict[str, Any] = field(default_factory=dict)
    contextual_retrieval: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IngestionSettings:
    chunk_size: int
    chunk_overlap: int
    splitter: str
    batch_size: int
    chunking: ChunkingSettings = field(default_factory=ChunkingSettings)
    chunk_refiner: Optional[Dict[str, Any]] = None  # 动态配置
    metadata_enricher: Optional[Dict[str, Any]] = None  # 动态配置
    metadata_enrichment: Optional[Dict[str, Any]] = None  # 结构化元数据增强配置
    document_quality: Optional[Dict[str, Any]] = None
    concurrent_upload: Dict[str, Any] = field(default_factory=dict)
    task_queue: Dict[str, Any] = field(default_factory=dict)
    parsing: Dict[str, Any] = field(default_factory=dict)
    supported_extensions: List[str] = field(
        default_factory=lambda: DEFAULT_SUPPORTED_EXTENSIONS.copy()
    )


@dataclass(frozen=True)
class QueryCacheSettings:
    enabled: bool = True
    max_size: int = 128
    ttl_seconds: int = 300


@dataclass(frozen=True)
class EmbeddingCacheSettings:
    enabled: bool = True
    db_path: str = "./data/db/embedding_cache.db"


@dataclass(frozen=True)
class HallucinationGuardSettings:
    enabled: bool = True


@dataclass(frozen=True)
class ClaimExtractionSettings:
    enabled: bool = True
    provider: str = "rule_based"
    max_claims: int = 20
    llm: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CitationVerificationSettings:
    enabled: bool = True
    min_support_score: float = 0.35
    require_citations_for_factual_claims: bool = True
    allow_uncited_refusal_answer: bool = True


@dataclass(frozen=True)
class RefusalSettings:
    enabled: bool = True
    refuse_on_no_context: bool = True
    refuse_on_low_score: bool = True
    refuse_on_no_valid_citation: bool = True
    refuse_on_prompt_injection: bool = True
    refuse_on_unsupported_claims: bool = True
    low_score_threshold: float = 0.2
    max_unsupported_claim_ratio: float = 0.35
    min_citation_coverage: float = 0.5


@dataclass(frozen=True)
class ConfidenceSettings:
    enabled: bool = True
    high_threshold: float = 0.75
    medium_threshold: float = 0.45


@dataclass(frozen=True)
class SourceConflictSettings:
    enabled: bool = True
    strict_mode: bool = False


@dataclass(frozen=True)
class SafetySettings:
    prompt_injection_detection: bool = True


@dataclass(frozen=True)
class AnswerGenerationSettings:
    enabled: bool = True
    default_mode: str = "contexts"
    min_contexts: int = 1
    min_score: float = 0.2
    max_context_chars: int = 8000
    default_answer_style: str = "concise"
    timeout_seconds: float = 20.0
    hallucination_guard: HallucinationGuardSettings = field(
        default_factory=HallucinationGuardSettings
    )


@dataclass(frozen=True)
class ResponseSettings:
    answer_generation: AnswerGenerationSettings = field(
        default_factory=AnswerGenerationSettings
    )
    claim_extraction: ClaimExtractionSettings = field(default_factory=ClaimExtractionSettings)
    citation_verification: CitationVerificationSettings = field(default_factory=CitationVerificationSettings)
    refusal: RefusalSettings = field(default_factory=RefusalSettings)
    confidence: ConfidenceSettings = field(default_factory=ConfidenceSettings)
    source_conflict: SourceConflictSettings = field(default_factory=SourceConflictSettings)
    safety: SafetySettings = field(default_factory=SafetySettings)


@dataclass(frozen=True)
class PerformanceSettings:
    query_cache: QueryCacheSettings = field(default_factory=QueryCacheSettings)
    embedding_cache: EmbeddingCacheSettings = field(default_factory=EmbeddingCacheSettings)


@dataclass(frozen=True)
class Settings:
    llm: LLMSettings
    embedding: EmbeddingSettings
    vector_store: VectorStoreSettings
    retrieval: RetrievalSettings
    rerank: RerankSettings
    evaluation: EvaluationSettings
    observability: ObservabilitySettings
    bailian_free_tier: BailianFreeTierSettings = field(
        default_factory=BailianFreeTierSettings
    )
    security: SecuritySettings = field(default_factory=SecuritySettings)
    ingestion: Optional[IngestionSettings] = None
    vision_llm: Optional[VisionLLMSettings] = None
    vision_embedding: VisionEmbeddingSettings = field(
        default_factory=VisionEmbeddingSettings
    )
    page_retrieval: PageRetrievalSettings = field(
        default_factory=PageRetrievalSettings
    )
    video_ingestion: VideoIngestionSettings = field(
        default_factory=VideoIngestionSettings
    )
    performance: PerformanceSettings = field(default_factory=PerformanceSettings)
    response: ResponseSettings = field(default_factory=ResponseSettings)
    api: APISettings = field(default_factory=APISettings)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Settings":
        if not isinstance(data, dict):
            raise SettingsError("Settings root must be a mapping")

        llm = _require_mapping(data, "llm", "settings")
        embedding = _require_mapping(data, "embedding", "settings")
        vector_store = _require_mapping(data, "vector_store", "settings")
        retrieval = _require_mapping(data, "retrieval", "settings")
        rerank = _require_mapping(data, "rerank", "settings")
        evaluation = _require_mapping(data, "evaluation", "settings")
        observability = _require_mapping(data, "observability", "settings")
        vision_embedding = _optional_mapping(data.get("vision_embedding"))
        page_retrieval = _optional_mapping(data.get("page_retrieval"))
        video_ingestion = _optional_mapping(data.get("video_ingestion"))

        ingestion_settings = None
        if "ingestion" in data:
            ingestion = _require_mapping(data, "ingestion", "settings")
            legacy_chunk_size = _require_int(ingestion, "chunk_size", "ingestion")
            legacy_chunk_overlap = _require_int(ingestion, "chunk_overlap", "ingestion")
            legacy_splitter = _require_str(ingestion, "splitter", "ingestion")
            chunking = _optional_mapping(ingestion.get("chunking"))
            chunking_settings = ChunkingSettings(
                strategy=str(chunking.get("strategy") or legacy_splitter or "recursive"),
                chunk_size=_int_or_default(chunking.get("chunk_size"), legacy_chunk_size, 1),
                chunk_overlap=_int_or_default(
                    chunking.get("chunk_overlap"),
                    legacy_chunk_overlap,
                    0,
                ),
                recursive=_optional_mapping(chunking.get("recursive")),
                markdown_header=_optional_mapping(chunking.get("markdown_header")),
                semantic=_optional_mapping(chunking.get("semantic")),
                parent_child=_optional_mapping(chunking.get("parent_child")),
                sliding_window=_optional_mapping(chunking.get("sliding_window")),
                section_aware=_optional_mapping(chunking.get("section_aware")),
                table_aware=_optional_mapping(chunking.get("table_aware")),
                code_aware=_optional_mapping(chunking.get("code_aware")),
                parent_child_retrieval=_optional_mapping(chunking.get("parent_child_retrieval")),
                metadata=_optional_mapping(chunking.get("metadata")),
                quality=_optional_mapping(chunking.get("quality")),
                contextual_retrieval=_optional_mapping(chunking.get("contextual_retrieval")),
            )
            ingestion_settings = IngestionSettings(
                chunk_size=legacy_chunk_size,
                chunk_overlap=legacy_chunk_overlap,
                splitter=legacy_splitter,
                batch_size=_require_int(ingestion, "batch_size", "ingestion"),
                chunking=chunking_settings,
                chunk_refiner=ingestion.get("chunk_refiner"),  # 可选配置
                metadata_enricher=ingestion.get("metadata_enricher"),  # 可选配置
                metadata_enrichment=ingestion.get("metadata_enrichment"),  # 可选配置
                document_quality=ingestion.get("document_quality"),
                supported_extensions=_normalise_extensions(
                    ingestion.get("supported_extensions"),
                    "ingestion.supported_extensions",
                ),
            )

        if ingestion_settings is not None:
            object.__setattr__(
                ingestion_settings,
                "metadata_enricher",
                ingestion.get("metadata_enricher"),
            )
            object.__setattr__(
                ingestion_settings,
                "metadata_enrichment",
                ingestion.get("metadata_enrichment"),
            )
            object.__setattr__(
                ingestion_settings,
                "document_quality",
                ingestion.get("document_quality"),
            )
            object.__setattr__(
                ingestion_settings,
                "concurrent_upload",
                _optional_mapping(ingestion.get("concurrent_upload")),
            )
            object.__setattr__(
                ingestion_settings,
                "task_queue",
                _optional_mapping(ingestion.get("task_queue")),
            )
            object.__setattr__(
                ingestion_settings,
                "parsing",
                _optional_mapping(ingestion.get("parsing")),
            )

        vision_llm_settings = None
        if "vision_llm" in data:
            vision_llm = _require_mapping(data, "vision_llm", "settings")
            vision_llm_settings = VisionLLMSettings(
                enabled=_require_bool(vision_llm, "enabled", "vision_llm"),
                provider=_require_str(vision_llm, "provider", "vision_llm"),
                model=_require_str(vision_llm, "model", "vision_llm"),
                max_image_size=_require_int(vision_llm, "max_image_size", "vision_llm"),
                api_key=vision_llm.get("api_key"),
                api_version=vision_llm.get("api_version"),
                azure_endpoint=vision_llm.get("azure_endpoint"),
                deployment_name=vision_llm.get("deployment_name"),
                base_url=vision_llm.get("base_url"),
            )

        performance_settings = PerformanceSettings()
        if "performance" in data:
            performance = _require_mapping(data, "performance", "settings")

            query_cache_data = performance.get("query_cache") or {}
            if not isinstance(query_cache_data, dict):
                raise SettingsError("Expected mapping for field: performance.query_cache")

            embedding_cache_data = performance.get("embedding_cache") or {}
            if not isinstance(embedding_cache_data, dict):
                raise SettingsError("Expected mapping for field: performance.embedding_cache")

            performance_settings = PerformanceSettings(
                query_cache=QueryCacheSettings(
                    enabled=bool(query_cache_data.get("enabled", True)),
                    max_size=int(query_cache_data.get("max_size", 128)),
                    ttl_seconds=int(query_cache_data.get("ttl_seconds", 300)),
                ),
                embedding_cache=EmbeddingCacheSettings(
                    enabled=bool(embedding_cache_data.get("enabled", True)),
                    db_path=str(
                        embedding_cache_data.get(
                            "db_path",
                            "./data/db/embedding_cache.db",
                        )
                    ),
                ),
            )

        response_settings = ResponseSettings()
        if "response" in data:
            response = _require_mapping(data, "response", "settings")
            answer_generation = _optional_mapping(response.get("answer_generation"))
            guard_settings = _optional_mapping(answer_generation.get("hallucination_guard"))
            claim_settings = _optional_mapping(response.get("claim_extraction"))
            citation_settings = _optional_mapping(response.get("citation_verification"))
            refusal_settings = _optional_mapping(response.get("refusal"))
            confidence_settings = _optional_mapping(response.get("confidence"))
            conflict_settings = _optional_mapping(response.get("source_conflict"))
            safety_settings = _optional_mapping(response.get("safety"))
            response_settings = ResponseSettings(
                answer_generation=AnswerGenerationSettings(
                    enabled=bool(answer_generation.get("enabled", True)),
                    default_mode=str(answer_generation.get("default_mode", "contexts")),
                    min_contexts=_int_or_default(
                        answer_generation.get("min_contexts"),
                        1,
                        1,
                    ),
                    min_score=_float_or_default(
                        answer_generation.get("min_score"),
                        0.2,
                        0.0,
                    ),
                    max_context_chars=_int_or_default(
                        answer_generation.get("max_context_chars"),
                        8000,
                        1,
                    ),
                    default_answer_style=str(
                        answer_generation.get("default_answer_style", "concise")
                    ),
                    timeout_seconds=_float_or_default(
                        answer_generation.get("timeout_seconds"),
                        20.0,
                        0.001,
                    ),
                    hallucination_guard=HallucinationGuardSettings(
                        enabled=bool(guard_settings.get("enabled", True))
                    ),
                ),
                claim_extraction=ClaimExtractionSettings(
                    enabled=bool(claim_settings.get("enabled", True)),
                    provider=str(claim_settings.get("provider", "rule_based")),
                    max_claims=_int_or_default(claim_settings.get("max_claims"), 20, 1),
                    llm=_optional_mapping(claim_settings.get("llm")),
                ),
                citation_verification=CitationVerificationSettings(
                    enabled=bool(citation_settings.get("enabled", True)),
                    min_support_score=_float_or_default(
                        citation_settings.get("min_support_score"), 0.35, 0.0
                    ),
                    require_citations_for_factual_claims=bool(
                        citation_settings.get("require_citations_for_factual_claims", True)
                    ),
                    allow_uncited_refusal_answer=bool(
                        citation_settings.get("allow_uncited_refusal_answer", True)
                    ),
                ),
                refusal=RefusalSettings(
                    enabled=bool(refusal_settings.get("enabled", True)),
                    refuse_on_no_context=bool(refusal_settings.get("refuse_on_no_context", True)),
                    refuse_on_low_score=bool(refusal_settings.get("refuse_on_low_score", True)),
                    refuse_on_no_valid_citation=bool(
                        refusal_settings.get("refuse_on_no_valid_citation", True)
                    ),
                    refuse_on_prompt_injection=bool(
                        refusal_settings.get("refuse_on_prompt_injection", True)
                    ),
                    refuse_on_unsupported_claims=bool(
                        refusal_settings.get("refuse_on_unsupported_claims", True)
                    ),
                    low_score_threshold=_float_or_default(
                        refusal_settings.get("low_score_threshold"), 0.2, 0.0
                    ),
                    max_unsupported_claim_ratio=_float_or_default(
                        refusal_settings.get("max_unsupported_claim_ratio"), 0.35, 0.0
                    ),
                    min_citation_coverage=_float_or_default(
                        refusal_settings.get("min_citation_coverage"), 0.5, 0.0
                    ),
                ),
                confidence=ConfidenceSettings(
                    enabled=bool(confidence_settings.get("enabled", True)),
                    high_threshold=_float_or_default(
                        confidence_settings.get("high_threshold"), 0.75, 0.0
                    ),
                    medium_threshold=_float_or_default(
                        confidence_settings.get("medium_threshold"), 0.45, 0.0
                    ),
                ),
                source_conflict=SourceConflictSettings(
                    enabled=bool(conflict_settings.get("enabled", True)),
                    strict_mode=bool(conflict_settings.get("strict_mode", False)),
                ),
                safety=SafetySettings(
                    prompt_injection_detection=bool(
                        safety_settings.get("prompt_injection_detection", True)
                    )
                ),
            )

        rerank_top_k = _require_int(rerank, "top_k", "rerank")
        rerank_retry = _optional_mapping(rerank.get("retry"))
        rerank_cost = _optional_mapping(rerank.get("cost_limit"))
        rerank_circuit = _optional_mapping(rerank.get("circuit_breaker"))
        rerank_switching = _optional_mapping(rerank.get("provider_switching"))

        observability_redaction = _optional_mapping(observability.get("redaction"))
        observability_trace = _optional_mapping(observability.get("trace"))
        observability_retention = _optional_mapping(observability.get("retention"))
        observability_environment = str(
            observability.get(
                "environment",
                os.environ.get("APP_ENV", os.environ.get("ENVIRONMENT", "development")),
            )
            or "development"
        ).strip().lower()
        observability_settings = ObservabilitySettings(
            log_level=_require_str(observability, "log_level", "observability"),
            trace_enabled=_require_bool(observability, "trace_enabled", "observability"),
            trace_file=_require_str(observability, "trace_file", "observability"),
            structured_logging=_require_bool(observability, "structured_logging", "observability"),
            environment=observability_environment,
            audit_file=str(observability.get("audit_file", "./logs/audit.jsonl")),
            operational_file=str(observability.get("operational_file", "./logs/operational.jsonl")),
            redaction=RedactionSettings(
                enabled=bool(observability_redaction.get("enabled", True)),
                max_text_length=_int_or_default(observability_redaction.get("max_text_length"), 256, 1),
                hash_user_id=bool(observability_redaction.get("hash_user_id", True)),
            ),
            trace=TraceSettings(
                include_chunk_text=bool(observability_trace.get("include_chunk_text", False)),
                include_prompt=bool(observability_trace.get("include_prompt", False)),
                sampling_rate=_float_or_default(observability_trace.get("sampling_rate"), 1.0, 0.0),
            ),
            retention=RetentionSettings(
                max_days=_int_or_default(observability_retention.get("max_days"), 30, 0),
                max_file_size_mb=_int_or_default(observability_retention.get("max_file_size_mb"), 100, 1),
                rotation_count=_int_or_default(observability_retention.get("rotation_count"), 5, 1),
            ),
        )
        # Force policy validation even when settings are loaded from a minimal
        # test configuration.
        from src.observability.redaction import RedactionConfig

        RedactionConfig(
            enabled=observability_settings.redaction.enabled,
            max_text_length=observability_settings.redaction.max_text_length,
            hash_user_id=observability_settings.redaction.hash_user_id,
            include_chunk_text=observability_settings.trace.include_chunk_text,
            include_prompt=observability_settings.trace.include_prompt,
            sampling_rate=observability_settings.trace.sampling_rate,
            environment=observability_settings.environment,
        )

        security_data = _optional_mapping(data.get("security"))
        security_jwt = _optional_mapping(security_data.get("jwt"))
        security_acl = _optional_mapping(security_data.get("acl"))
        security_settings = SecuritySettings(
            enabled=bool(security_data.get("enabled", True)),
            mode=str(security_data.get("mode", "local-dev")).strip().lower(),
            require_tenant=bool(security_data.get("require_tenant", False)),
            require_authentication=bool(security_data.get("require_authentication", False)),
            default_local_tenant=str(security_data.get("default_local_tenant", "local")),
            default_local_user=str(security_data.get("default_local_user", "local-user")),
            jwt=JWTSettings(
                issuer=str(security_jwt.get("issuer", "")),
                audience=str(security_jwt.get("audience", "")),
                secret=str(security_jwt.get("secret", os.environ.get("JWT_SECRET", ""))),
            ),
            acl=ACLSettings(enabled=bool(security_acl.get("enabled", True))),
        )

        # P1 production API settings are intentionally optional so existing
        # stdio/dashboard configurations remain valid.  Nested API settings
        # take precedence, while the top-level aliases are accepted for
        # backwards-compatible hand-written YAML files.
        api_data = _optional_mapping(data.get("api"))

        def _api_mapping(name: str) -> Dict[str, Any]:
            nested = api_data.get(name)
            if isinstance(nested, dict):
                return nested
            legacy = data.get(name)
            return legacy if isinstance(legacy, dict) else {}

        api_auth = _api_mapping("auth")
        api_jwt = _optional_mapping(api_auth.get("jwt"))
        api_rate_limit = _api_mapping("rate_limit")
        api_tenant_limit = _optional_mapping(api_rate_limit.get("tenant"))
        api_user_limit = _optional_mapping(api_rate_limit.get("user"))
        api_limits = _api_mapping("limits")
        api_timeout = _api_mapping("timeout")
        api_gateway = _api_mapping("mcp_gateway")
        api_environment = str(
            api_data.get("environment", observability_environment)
            or observability_environment
        ).strip().lower()
        api_auth_mode = str(
            api_auth.get("mode", security_settings.mode) or security_settings.mode
        ).strip().lower()
        api_settings = APISettings(
            enabled=bool(api_data.get("enabled", True)),
            host=str(api_data.get("host", "0.0.0.0")),
            port=_int_or_default(api_data.get("port"), 8000, 1),
            environment=api_environment,
            auth=APIAuthSettings(
                mode=api_auth_mode,
                allow_local_dev_without_auth=bool(
                    api_auth.get("allow_local_dev_without_auth", True)
                ),
                algorithm=str(
                    api_jwt.get("algorithm", api_auth.get("algorithm", "HS256"))
                ).upper(),
                secret=str(
                    api_jwt.get(
                        "secret",
                        api_auth.get("secret", os.environ.get("JWT_SECRET", "")),
                    )
                ),
                issuer=str(api_jwt.get("issuer", api_auth.get("issuer", "rag-api"))),
                audience=str(
                    api_jwt.get("audience", api_auth.get("audience", "rag-clients"))
                ),
                leeway_seconds=_int_or_default(
                    api_jwt.get("leeway_seconds", api_auth.get("leeway_seconds", 30)),
                    30,
                    0,
                ),
            ),
            rate_limit=APIRateLimitSettings(
                enabled=bool(api_rate_limit.get("enabled", True)),
                backend=str(api_rate_limit.get("backend", "memory")).lower(),
                tenant=APIRateLimitRule(
                    requests=_int_or_default(api_tenant_limit.get("requests"), 120, 1),
                    window_seconds=_int_or_default(
                        api_tenant_limit.get("window_seconds"), 60, 1
                    ),
                ),
                user=APIRateLimitRule(
                    requests=_int_or_default(api_user_limit.get("requests"), 60, 1),
                    window_seconds=_int_or_default(
                        api_user_limit.get("window_seconds"), 60, 1
                    ),
                ),
            ),
            limits=APILimitsSettings(
                max_request_body_bytes=_int_or_default(
                    api_limits.get("max_request_body_bytes"), 10 * 1024 * 1024, 1
                )
            ),
            timeout=APITimeoutSettings(
                query_seconds=_float_or_default(api_timeout.get("query_seconds"), 30.0, 0.001),
                retrieval_seconds=_float_or_default(
                    api_timeout.get("retrieval_seconds"), 8.0, 0.001
                ),
                rerank_seconds=_float_or_default(
                    api_timeout.get("rerank_seconds"), 10.0, 0.001
                ),
                llm_seconds=_float_or_default(api_timeout.get("llm_seconds"), 20.0, 0.001),
                ingestion_seconds=_float_or_default(
                    api_timeout.get("ingestion_seconds"), 300.0, 0.001
                ),
            ),
            mcp_gateway=APIMCPGatewaySettings(enabled=bool(api_gateway.get("enabled", True))),
        )

        settings = cls(
            llm=LLMSettings(
                provider=_require_str(llm, "provider", "llm"),
                model=_require_str(llm, "model", "llm"),
                temperature=_require_number(llm, "temperature", "llm"),
                max_tokens=_require_int(llm, "max_tokens", "llm"),
                extra_body=llm.get("extra_body") if isinstance(llm.get("extra_body"), dict) else None,
                api_key=llm.get("api_key"),
                api_version=llm.get("api_version"),
                azure_endpoint=llm.get("azure_endpoint"),
                deployment_name=llm.get("deployment_name"),
                base_url=llm.get("base_url"),
            ),
            embedding=EmbeddingSettings(
                provider=_require_str(embedding, "provider", "embedding"),
                model=_require_str(embedding, "model", "embedding"),
                dimensions=_require_int(embedding, "dimensions", "embedding"),
                max_batch_size=_optional_positive_int(
                    embedding,
                    "max_batch_size",
                    "embedding",
                ),
                api_key=embedding.get("api_key"),
                api_version=embedding.get("api_version"),
                azure_endpoint=embedding.get("azure_endpoint"),
                deployment_name=embedding.get("deployment_name"),
                base_url=embedding.get("base_url"),
            ),
            vision_embedding=VisionEmbeddingSettings(
                enabled=bool(vision_embedding.get("enabled", False)),
                provider=str(vision_embedding.get("provider") or "none").lower(),
                model=str(
                    vision_embedding.get("model") or "multimodal-embedding-v1"
                ),
                dimensions=_int_or_default(
                    vision_embedding.get("dimensions"),
                    1024,
                    1,
                ),
                batch_size=_int_or_default(
                    vision_embedding.get("batch_size"),
                    8,
                    1,
                ),
                timeout_seconds=_float_or_default(
                    vision_embedding.get("timeout_seconds"),
                    30.0,
                    0.001,
                ),
                max_retries=_int_or_default(
                    vision_embedding.get("max_retries"),
                    2,
                    0,
                ),
                retrieval_top_k=_int_or_default(
                    vision_embedding.get("retrieval_top_k"),
                    20,
                    1,
                ),
                retrieval_weight=_float_or_default(
                    vision_embedding.get("retrieval_weight"),
                    0.5,
                    0.0,
                ),
                max_image_bytes=_int_or_default(
                    vision_embedding.get("max_image_bytes"),
                    3 * 1024 * 1024,
                    1,
                ),
                base_url=str(
                    vision_embedding.get("base_url")
                    or (
                        "https://dashscope.aliyuncs.com/api/v1/services/embeddings/"
                        "multimodal-embedding/multimodal-embedding"
                    )
                ),
                api_key=vision_embedding.get("api_key"),
                device=str(vision_embedding.get("device") or "cpu"),
                cache_enabled=bool(
                    vision_embedding.get("cache_enabled", True)
                ),
                cache_path=str(
                    vision_embedding.get("cache_path")
                    or "./data/db/vision_embedding_cache.db"
                ),
            ),
            page_retrieval=PageRetrievalSettings(
                enabled=bool(page_retrieval.get("enabled", False)),
                provider=str(page_retrieval.get("provider") or "colpali").lower(),
                  model=str(
                      page_retrieval.get("model") or "vidore/colqwen2.5-v0.2"
                  ),
                  device=str(page_retrieval.get("device") or "cpu"),
                  dtype=str(page_retrieval.get("dtype") or "auto").lower(),
                dpi=_int_or_default(page_retrieval.get("dpi"), 150, 72),
                batch_size=_int_or_default(
                    page_retrieval.get("batch_size"), 1, 1
                ),
                top_k=_int_or_default(page_retrieval.get("top_k"), 5, 1),
                max_pages=_int_or_default(
                    page_retrieval.get("max_pages"), 1000, 1
                ),
                storage_path=str(
                    page_retrieval.get("storage_path") or "./data/db/lancedb"
                ),
                page_image_dir=str(
                    page_retrieval.get("page_image_dir")
                    or "./data/db/page_images"
                ),
            ),
            video_ingestion=VideoIngestionSettings(
                enabled=bool(video_ingestion.get("enabled", False)),
                frame_interval_seconds=_float_or_default(
                    video_ingestion.get("frame_interval_seconds"), 10.0, 0.1
                ),
                asr_model=str(video_ingestion.get("asr_model") or "small"),
                device=str(video_ingestion.get("device") or "cpu"),
                compute_type=str(video_ingestion.get("compute_type") or "int8"),
                max_duration_minutes=_float_or_default(
                    video_ingestion.get("max_duration_minutes"), 60.0, 0.1
                ),
                output_dir=str(
                    video_ingestion.get("output_dir")
                    or "./data/db/video_frames"
                ),
            ),
            vector_store=VectorStoreSettings(
                provider=_require_str(vector_store, "provider", "vector_store"),
                persist_directory=_require_str(vector_store, "persist_directory", "vector_store"),
                collection_name=_require_str(vector_store, "collection_name", "vector_store"),
                qdrant=_optional_mapping(vector_store.get("qdrant")),
                opensearch=_optional_mapping(vector_store.get("opensearch")),
                pgvector=_optional_mapping(vector_store.get("pgvector")),
            ),
            retrieval=RetrievalSettings(
                dense_top_k=_require_int(retrieval, "dense_top_k", "retrieval"),
                sparse_top_k=_require_int(retrieval, "sparse_top_k", "retrieval"),
                fusion_top_k=_require_int(retrieval, "fusion_top_k", "retrieval"),
                rrf_k=_require_int(retrieval, "rrf_k", "retrieval"),
                sparse_backend=str(retrieval.get("sparse_backend", "sqlite_fts5")),
                fts5=FTS5Settings(
                    db_path=str(
                        _optional_mapping(retrieval.get("fts5")).get(
                            "db_path",
                            "./data/db/sparse_fts5.db",
                        )
                    ),
                    tokenizer=str(
                        _optional_mapping(retrieval.get("fts5")).get(
                            "tokenizer",
                            "unicode61",
                        )
                    ),
                    match_mode=str(
                        _optional_mapping(retrieval.get("fts5")).get(
                            "match_mode",
                            "or",
                        )
                    ),
                    busy_timeout_ms=_int_or_default(
                        _optional_mapping(retrieval.get("fts5")).get("busy_timeout_ms"),
                        10000,
                        1,
                    ),
                    max_retries=_int_or_default(
                        _optional_mapping(retrieval.get("fts5")).get("max_retries"),
                        3,
                        0,
                    ),
                ),
                query_rewrite=_optional_mapping(retrieval.get("query_rewrite")),
                tokenizer=_optional_mapping(retrieval.get("tokenizer")),
                boosting=_optional_mapping(retrieval.get("boosting")),
            ),
            rerank=RerankSettings(
                enabled=_require_bool(rerank, "enabled", "rerank"),
                provider=_require_str(rerank, "provider", "rerank"),
                model=_require_str(rerank, "model", "rerank"),
                top_k=rerank_top_k,
                candidate_top_k=_int_or_default(
                    rerank.get("candidate_top_k"),
                    max(rerank_top_k * 2, rerank_top_k),
                    1,
                ),
                output_top_k=_int_or_default(
                    rerank.get("output_top_k"),
                    rerank_top_k,
                    1,
                ),
                timeout_seconds=_float_or_default(
                    rerank.get("timeout_seconds", rerank.get("timeout")),
                    30.0,
                    0.001,
                ),
                fallback_on_timeout=bool(
                    rerank.get(
                        "fallback_on_timeout",
                        rerank.get("fallback_on_error", True),
                    )
                ),
                fallback_on_error=bool(rerank.get("fallback_on_error", True)),
                api_key=(
                    str(rerank.get("api_key")).strip()
                    if rerank.get("api_key") is not None
                    and str(rerank.get("api_key")).strip()
                    else None
                ),
                endpoint=(
                    str(rerank.get("endpoint")).strip()
                    if rerank.get("endpoint") is not None
                    and str(rerank.get("endpoint")).strip()
                    else None
                ),
                api_format=(
                    str(rerank.get("api_format", "dashscope")).strip().lower()
                    or "dashscope"
                ),
                instruct=(
                    str(rerank.get("instruct")).strip()
                    if rerank.get("instruct") is not None
                    and str(rerank.get("instruct")).strip()
                    else None
                ),
                return_documents=bool(rerank.get("return_documents", True)),
                retry=rerank_retry,
                cost_limit=rerank_cost,
                circuit_breaker=rerank_circuit,
                provider_switching=rerank_switching,
                retry_enabled=bool(rerank_retry.get("enabled", rerank.get("retry_enabled", False))),
                max_attempts=_int_or_default(rerank_retry.get("max_attempts"), 1, 1),
                backoff_seconds=_float_or_default(rerank_retry.get("backoff_seconds"), 0.5, 0.0),
                cost_limit_enabled=bool(rerank_cost.get("enabled", rerank.get("cost_limit_enabled", False))),
                max_candidates_per_query=_int_or_default(
                    rerank_cost.get("max_candidates_per_query"), 50, 1
                ),
                max_estimated_cost_per_query=_float_or_default(
                    rerank_cost.get("max_estimated_cost_per_query"), 0.05, 0.0
                ),
                estimated_cost_per_candidate=_float_or_default(
                    rerank_cost.get("estimated_cost_per_candidate"), 0.001, 0.0
                ),
                circuit_breaker_enabled=bool(
                    rerank_circuit.get("enabled", rerank.get("circuit_breaker_enabled", False))
                ),
                failure_threshold=_int_or_default(rerank_circuit.get("failure_threshold"), 5, 1),
                reset_after_seconds=_float_or_default(
                    rerank_circuit.get("reset_after_seconds"), 60.0, 0.001
                ),
                provider_switching_enabled=bool(
                    rerank_switching.get("enabled", rerank.get("provider_switching_enabled", False))
                ),
            ),
            evaluation=EvaluationSettings(
                enabled=_require_bool(evaluation, "enabled", "evaluation"),
                provider=_require_str(evaluation, "provider", "evaluation"),
                metrics=[str(item) for item in _require_list(evaluation, "metrics", "evaluation")],
            ),
            observability=observability_settings,
            bailian_free_tier=_parse_bailian_free_tier(
                data.get("bailian_free_tier")
            ),
            security=security_settings,
            ingestion=ingestion_settings,
            vision_llm=vision_llm_settings,
            performance=performance_settings,
            response=response_settings,
            api=api_settings,
        )

        return settings


def validate_settings(settings: Settings) -> None:
    """Validate settings and raise SettingsError if invalid."""

    if not settings.llm.provider:
        raise SettingsError("Missing required field: llm.provider")
    if not settings.embedding.provider:
        raise SettingsError("Missing required field: embedding.provider")
    if not settings.vector_store.provider:
        raise SettingsError("Missing required field: vector_store.provider")
    if not settings.retrieval.rrf_k:
        raise SettingsError("Missing required field: retrieval.rrf_k")
    if not settings.rerank.provider:
        raise SettingsError("Missing required field: rerank.provider")
    if not settings.evaluation.provider:
        raise SettingsError("Missing required field: evaluation.provider")
    if not settings.observability.log_level:
        raise SettingsError("Missing required field: observability.log_level")
    if (
        settings.bailian_free_tier.enabled
        and settings.bailian_free_tier.strict
        and not any(
            model.confirmed_free_tier_only
            for model in settings.bailian_free_tier.text_generation.models
        )
    ):
        raise SettingsError(
            "Enabled strict free-tier routing requires a confirmed text_generation model"
        )
    if settings.security.mode not in {"local-dev", "development", "production", "prod"}:
        raise SettingsError("security.mode must be local-dev or production")
    if settings.security.mode in {"production", "prod"}:
        if not settings.security.enabled:
            raise SettingsError("security.enabled=false is forbidden in production")
        if not settings.security.require_tenant:
            raise SettingsError("production mode requires security.require_tenant=true")
        if not settings.security.require_authentication:
            raise SettingsError("production mode requires security.require_authentication=true")
        if not settings.observability.redaction.enabled:
            raise SettingsError("production mode requires observability.redaction.enabled=true")
        if settings.observability.trace.include_prompt:
            raise SettingsError("production mode forbids observability.trace.include_prompt=true")
    if settings.api.auth.mode not in {"local-dev", "development", "jwt", "production", "prod"}:
        raise SettingsError("api.auth.mode must be local-dev or jwt")
    if settings.api.environment in {"production", "prod"} and settings.api.auth.mode in {
        "local-dev",
        "development",
    }:
        raise SettingsError("production API cannot use local-dev authentication")


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from a YAML file and validate required fields.

    Args:
        path: Path to settings YAML.  Defaults to
            ``<repo>/config/settings.yaml`` (absolute, CWD-independent).
    """
    # Environment variables already set in the process take precedence;
    # .env only fills in the gaps (load_dotenv default: override=False).
    load_dotenv(REPO_ROOT / ".env")

    settings_path = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
    if not settings_path.is_absolute():
        settings_path = resolve_path(settings_path)
    if not settings_path.exists():
        if path is None and EXAMPLE_SETTINGS_PATH.exists():
            logger.warning(
                "Settings file not found: %s — falling back to %s. "
                "Copy config/settings.example.yaml to config/settings.yaml to customize.",
                settings_path,
                EXAMPLE_SETTINGS_PATH,
            )
            settings_path = EXAMPLE_SETTINGS_PATH
        else:
            raise SettingsError(f"Settings file not found: {settings_path}")

    with settings_path.open("r", encoding="utf-8") as handle:
        raw_yaml = _expand_env_placeholders(handle.read())
        data = yaml.safe_load(raw_yaml)

    settings = Settings.from_dict(data or {})
    validate_settings(settings)
    return settings
