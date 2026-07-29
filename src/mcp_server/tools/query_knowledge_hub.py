"""MCP Tool: query_knowledge_hub

This tool provides knowledge retrieval capabilities through the MCP protocol.
It combines HybridSearch (Dense + Sparse + RRF Fusion) with optional Reranking
to find relevant documents and return formatted results with citations.

Usage via MCP:
    Tool name: query_knowledge_hub
    Input schema:
        - query (string, required): The search query
        - top_k (integer, optional): Number of results to return (default: 5)
        - collection (string, optional): Limit search to specific collection
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any, Dict, Hashable, List, Optional

from mcp import types

from src.core.query_engine.query_cache import LruTtlCache
from src.core.response.answer_generator import AnswerGenerator
from src.core.response.citation_verifier import CitationVerifier
from src.core.response.claim_extractor import (
    ClaimExtractor,
    NoopClaimExtractor,
    RuleBasedClaimExtractor,
)
from src.core.response.confidence import AnswerConfidenceScorer
from src.core.response.grounded_answer_builder import GroundedAnswerBuilder
from src.core.response.hallucination_guard import HallucinationGuard
from src.core.response.refusal_policy import RefusalPolicy, RefusalPolicyConfig
from src.core.response.response_builder import MCPToolResponse, ResponseBuilder
from src.core.response.safety import PromptInjectionDetector
from src.core.response.source_conflict import SourceConflictDetector
from src.core.settings import Settings, load_settings, resolve_path
from src.core.trace import TraceCollector, TraceContext
from src.core.types import RetrievalResult
from src.mcp_server.tools.query_knowledge_hub_formatting import (
    answer_generation_disabled_answer,
    answer_generation_failed_answer,
    build_error_response,
    context_summary,
    dedupe,
    format_answer_content,
    insufficient_answer,
    internal_error_message,
    invalid_parameters_message,
    no_results_answer,
    source_dicts,
    use_english,
)
from src.mcp_server.tools.query_knowledge_hub_handlers import (
    build_answer_response,
    build_contexts_response,
    retrieve_page_results,
    select_initializer,
)
from src.mcp_server.tools.query_knowledge_hub_schema import (
    TOOL_DESCRIPTION,
    TOOL_INPUT_SCHEMA,
    TOOL_NAME,
    QueryKnowledgeHubConfig,
)
from src.observability.audit import AuditLogger
from src.observability.redaction import redact_text
from src.security.acl_filter import ACLFilter
from src.security.context import RequestContext, resolve_request_context
from src.security.policy import ACLPolicy

if TYPE_CHECKING:
    from src.core.query_engine.hybrid_search import HybridSearch
    from src.core.query_engine.reranker import CoreReranker

logger = logging.getLogger(__name__)


class QueryKnowledgeHubTool:
    """MCP Tool for knowledge base queries.
    
    This class encapsulates the query_knowledge_hub tool logic,
    coordinating HybridSearch and Reranker to produce formatted results.
    
    Design Principles:
    - Lazy initialization: Components created on first use
    - Error resilience: Graceful handling of search/rerank failures
    - Configurable: All parameters from settings.yaml
    
    Example:
        >>> tool = QueryKnowledgeHubTool(settings)
        >>> result = await tool.execute(query="Azure 配置", top_k=5)
        >>> print(result.content)
    """
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        config: Optional[QueryKnowledgeHubConfig] = None,
        hybrid_search: Optional[HybridSearch] = None,
        reranker: Optional[CoreReranker] = None,
        response_builder: Optional[ResponseBuilder] = None,
        answer_generator: Optional[AnswerGenerator] = None,
        grounded_answer_builder: Optional[GroundedAnswerBuilder] = None,
        hallucination_guard: Optional[HallucinationGuard] = None,
        claim_extractor: Optional[ClaimExtractor] = None,
        citation_verifier: Optional[CitationVerifier] = None,
        refusal_policy: Optional[RefusalPolicy] = None,
        source_conflict_detector: Optional[SourceConflictDetector] = None,
        confidence_scorer: Optional[AnswerConfidenceScorer] = None,
        prompt_injection_detector: Optional[PromptInjectionDetector] = None,
        page_retriever: Optional[Any] = None,
    ) -> None:
        """Initialize QueryKnowledgeHubTool.
        
        Args:
            settings: Application settings. If None, loaded from default path.
            config: Tool configuration. If None, uses defaults.
            hybrid_search: Optional pre-configured HybridSearch instance.
            reranker: Optional pre-configured CoreReranker instance.
            response_builder: Optional pre-configured ResponseBuilder instance.
        """
        self._settings = settings
        self.config = config or QueryKnowledgeHubConfig()
        self._hybrid_search = hybrid_search
        self._reranker = reranker
        self._embedding_client = None
        self._response_builder = response_builder or ResponseBuilder()
        self._answer_generator = answer_generator
        self._grounded_answer_builder = grounded_answer_builder or GroundedAnswerBuilder()
        self._hallucination_guard = hallucination_guard or HallucinationGuard()
        self._claim_extractor = claim_extractor
        self._citation_verifier = citation_verifier
        self._refusal_policy = refusal_policy
        self._source_conflict_detector = source_conflict_detector
        self._confidence_scorer = confidence_scorer
        self._prompt_injection_detector = prompt_injection_detector
        self._page_retriever = page_retriever
        self._page_collection: Optional[str] = None
        self._query_cache: Optional[LruTtlCache[tuple[Hashable, ...], MCPToolResponse]] = None
        
        # Track initialization state
        self._initialized = False
        self._current_collection: Optional[str] = None

    def _ensure_page_initialized(self, collection: str) -> None:
        """Lazily initialize optional ColPali/LanceDB page retrieval."""
        if self._page_retriever is not None and self._page_collection in {None, collection}:
            self._page_collection = collection
            return
        config = getattr(self.settings, "page_retrieval", None)
        if config is None or not getattr(config, "enabled", False):
            raise ValueError(
                "Page retrieval is disabled. Set page_retrieval.enabled: true first."
            )
        from src.core.query_engine.page_retriever import PageRetriever

        self._page_retriever = PageRetriever.from_settings(
            self.settings,
            collection=collection,
        )
        if self._page_retriever is None:
            raise RuntimeError("Page retrieval provider could not be initialized")
        self._page_collection = collection

    def _get_query_cache(self) -> Optional[LruTtlCache[tuple[Hashable, ...], MCPToolResponse]]:
        cache_settings = getattr(getattr(self.settings, "performance", None), "query_cache", None)
        if cache_settings is None or not getattr(cache_settings, "enabled", True):
            return None

        if self._query_cache is None:
            self._query_cache = LruTtlCache(
                max_size=getattr(cache_settings, "max_size", 128),
                ttl_seconds=getattr(cache_settings, "ttl_seconds", 300),
            )
        return self._query_cache

    def clear_query_cache(self) -> None:
        """Clear cached query responses for this tool instance."""
        if self._query_cache is not None:
            self._query_cache.clear()

    def _build_cache_key(
        self,
        query: str,
        top_k: int,
        collection: str,
        mode: str,
        include_sources: bool,
        include_citations: bool,
        answer_style: str,
        language: str,
        request_context: Optional[RequestContext] = None,
    ) -> tuple[Hashable, ...]:
        normalized_query = " ".join(query.split())
        return (
            normalized_query,
            top_k,
            collection,
            mode,
            include_sources,
            include_citations,
            answer_style,
            language,
            request_context.tenant_id if request_context else "",
            request_context.user_id if request_context else "",
            tuple(request_context.roles) if request_context else (),
            request_context.department if request_context else "",
            self.config.enable_rerank,
            getattr(self.settings.embedding, "provider", ""),
            getattr(self.settings.embedding, "model", ""),
            getattr(self.settings.rerank, "enabled", False),
            getattr(self.settings.rerank, "provider", ""),
            getattr(self.settings.rerank, "model", ""),
            getattr(self.settings.rerank, "top_k", 0),
        )
    
    @property
    def settings(self) -> Settings:
        """Get settings, loading if necessary."""
        if self._settings is None:
            self._settings = load_settings()
        return self._settings
    
    def _ensure_initialized(self, collection: str) -> None:
        """Ensure search components are initialized for the given collection.
        
        Caching strategy (balances speed vs freshness):
        - **Fully cached** (stateless, never go stale): embedding client,
          reranker, query processor, settings.
        - **Cached until collection changes**: vector store (ChromaDB
          PersistentClient reads from SQLite — sees data written by other
          processes), dense retriever, hybrid search.
        - **Auto-refreshes on every query**: BM25 sparse index — the
          ``SparseRetriever._ensure_index_loaded()`` always reloads from
          disk, so the cached SparseRetriever object is fine.
        
        Only when *collection* changes do we tear down and rebuild.
        
        Args:
            collection: Target collection name.
        """
        # Always rebuild vector_store and retriever components so that
        # data ingested by other processes (e.g. Dashboard) is visible
        # immediately without requiring an MCP Server restart.
        
        logger.info(f"Initializing query components for collection: {collection}")
        
        # Import here to avoid circular imports and allow lazy loading
        from src.core.query_engine.dense_retriever import create_dense_retriever
        from src.core.query_engine.hybrid_search import create_hybrid_search
        from src.core.query_engine.query_processor import QueryProcessor
        from src.core.query_engine.reranker import create_core_reranker
        from src.core.query_engine.sparse_retriever import create_sparse_retriever
        from src.libs.embedding.embedding_factory import EmbeddingFactory
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory
        
        # === Fully cached components (stateless, never go stale) ===
        if self._embedding_client is None:
            self._embedding_client = EmbeddingFactory.create(self.settings)
        
        if self._reranker is None:
            self._reranker = create_core_reranker(settings=self.settings)
        
        # === Rebuild for new collection ===
        # ChromaDB PersistentClient uses SQLite under the hood —
        # concurrent readers see committed writes from other processes
        # (dashboard ingestion), so caching the client is safe.
        vector_store = VectorStoreFactory.create(
            self.settings,
            collection_name=collection,
        )
        
        dense_retriever = create_dense_retriever(
            settings=self.settings,
            embedding_client=self._embedding_client,
            vector_store=vector_store,
        )
        
        # BM25Indexer just holds the index dir path; the SparseRetriever
        # calls _ensure_index_loaded() on every search, which always
        # reloads from disk — so it picks up dashboard-written data.
        sparse_retriever = create_sparse_retriever(
            settings=self.settings,
            vector_store=vector_store,
            index_dir=str(resolve_path(f"data/db/bm25/{collection}")),
        )
        sparse_retriever.default_collection = collection
        
        query_processor = QueryProcessor()
        self._hybrid_search = create_hybrid_search(
            settings=self.settings,
            query_processor=query_processor,
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
            collection=collection,
        )
        
        self._current_collection = collection
        self._initialized = True
        logger.info(f"Query components initialized for collection: {collection}")
    
    async def execute(
        self,
        query: str,
        top_k: Optional[int] = None,
        collection: Optional[str] = None,
        mode: Optional[str] = None,
        include_sources: bool = True,
        include_citations: bool = True,
        answer_style: Optional[str] = None,
        language: str = "auto",
        context: Optional[RequestContext] = None,
        authorization: Optional[str] = None,
    ) -> MCPToolResponse:
        """Execute the query_knowledge_hub tool.
        
        Args:
            query: Search query string.
            top_k: Maximum results to return.
            collection: Target collection name.
            
        Returns:
            MCPToolResponse with formatted content and citations.
            
        Raises:
            ValueError: If query is empty or invalid.
        """
        # Validate query
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        # Apply defaults
        effective_top_k = min(
            top_k or self.config.default_top_k,
            self.config.max_top_k
        )
        effective_collection = collection or self.config.default_collection
        answer_settings = self._answer_generation_settings()
        effective_mode = self._normalize_mode(mode or getattr(answer_settings, "default_mode", "contexts"))
        effective_answer_style = self._normalize_answer_style(
            answer_style or getattr(answer_settings, "default_answer_style", "concise")
        )
        effective_language = self._normalize_language(language)
        request_context = resolve_request_context(
            self.settings,
            context=context,
            authorization=authorization,
        )
        security = getattr(self.settings, "security", None)
        acl_settings = getattr(security, "acl", None)
        acl_enabled = bool(getattr(security, "enabled", True)) and bool(getattr(acl_settings, "enabled", True))
        
        logger.info(
            f"Executing query_knowledge_hub: query='{query[:50]}...', "
            f"top_k={effective_top_k}, collection={effective_collection}"
        )
        
        trace = TraceContext(
            trace_type="query",
            trace_id=request_context.trace_id,
            request_id=request_context.request_id,
            tenant_id=request_context.tenant_id or "",
        )
        trace.configure_security(self.settings)
        trace.set_context(
            user_id=request_context.user_id,
            operation="query_knowledge_hub",
            model=getattr(getattr(self.settings, "llm", None), "model", None),
        )
        trace.metadata["query"] = query[:200]
        trace.metadata["top_k"] = effective_top_k
        trace.metadata["collection"] = effective_collection
        trace.metadata["source"] = "mcp"
        trace.metadata["mode"] = effective_mode
        trace.metadata["answer_generation_enabled"] = bool(getattr(answer_settings, "enabled", True))
        trace.metadata["answer_style"] = effective_answer_style
        trace.metadata["language"] = effective_language

        try:
            cache_key = self._build_cache_key(
                query,
                effective_top_k,
                effective_collection,
                effective_mode,
                include_sources,
                include_citations,
                effective_answer_style,
                effective_language,
                request_context,
            )
            query_cache = self._get_query_cache()
            _cache_t0 = time.perf_counter()
            cached_response = query_cache.get(cache_key) if query_cache is not None else None
            _cache_elapsed = (time.perf_counter() - _cache_t0) * 1000.0

            if cached_response is not None:
                cached_response.metadata["cache_hit"] = True
                trace.metadata["cache_hit"] = True
                trace.record_stage(
                    "query_cache",
                    {
                        "enabled": True,
                        "hit": True,
                        "key_fields": {
                            "top_k": effective_top_k,
                            "collection": effective_collection,
                            "mode": effective_mode,
                        },
                    },
                    elapsed_ms=_cache_elapsed,
                )
                trace.status = "success"
                self._collect_trace(trace)
                self._write_audit(
                    trace=trace,
                    query=query,
                    resource=effective_collection,
                    document_ids=self._document_ids_from_response(cached_response),
                    success=True,
                )
                return cached_response

            trace.metadata["cache_hit"] = False
            trace.record_stage(
                "query_cache",
                {
                    "enabled": query_cache is not None,
                    "hit": False,
                    "key_fields": {
                        "top_k": effective_top_k,
                        "collection": effective_collection,
                        "mode": effective_mode,
                    },
                },
                elapsed_ms=_cache_elapsed,
            )

            # Initialize components for collection
            # Run blocking I/O (embedding API, ChromaDB, BM25) in a thread
            # to avoid blocking the async event loop / MCP stdio transport
            _init_t0 = time.perf_counter()
            initializer = select_initializer(self, effective_mode)
            await asyncio.to_thread(initializer, effective_collection)
            _init_elapsed = (time.perf_counter() - _init_t0) * 1000.0
            trace.record_stage("initialization", {
                "collection": effective_collection,
                "cold_start": _init_elapsed > 500,  # >500ms ≈ cold
            }, elapsed_ms=_init_elapsed)
            
            # Perform hybrid search (blocking: embedding API + DB queries)
            if effective_mode == "page":
                results = await asyncio.to_thread(
                    retrieve_page_results,
                    self,
                    query,
                    effective_top_k,
                    request_context,
                )
            else:
                results = await asyncio.to_thread(
                    self._perform_search_compat,
                    query,
                    effective_top_k,
                    trace,
                    request_context,
                )
            if acl_enabled:
                acl_result = ACLFilter(ACLPolicy(enabled=True)).filter_results(
                    results,
                    request_context,
                    overfetch_limit=max(effective_top_k, 1),
                )
                results = acl_result.results
            
            # Apply reranking if enabled (may call LLM API)
            if effective_mode != "page" and self.config.enable_rerank and results:
                results = await asyncio.to_thread(
                    self._apply_rerank, query, results, effective_top_k, trace,
                )
            
            if effective_mode == "answer":
                response = await asyncio.to_thread(
                    self._build_answer_response,
                    query,
                    results,
                    effective_collection,
                    effective_answer_style,
                    effective_language,
                    include_sources,
                    include_citations,
                    trace,
                    request_context,
                )
            else:
                response = self._build_contexts_response(
                    results=results,
                    query=query,
                    collection=effective_collection,
                    include_sources=include_sources,
                    include_citations=include_citations,
                    trace=trace,
                    response_mode=effective_mode,
                )
            response.metadata["cache_hit"] = False
            
            # Store final results in trace for dashboard display
            trace.metadata["final_results"] = [
                {
                    "chunk_id": r.chunk_id,
                    "document_id": self._document_id_from_result(r),
                    "score": round(r.score, 4),
                    "redacted_preview": redact_text(r.text or "", max_length=256),
                    "source": r.metadata.get("source_path", r.metadata.get("source", "")),
                    "title": r.metadata.get("title", ""),
                }
                for r in results
            ]

            logger.info(
                f"query_knowledge_hub completed: {len(results)} results, "
                f"is_empty={response.is_empty}"
            )

            if query_cache is not None and "error" not in response.metadata:
                query_cache.set(cache_key, response)
            
            trace.status = "failed" if "error" in response.metadata else "success"
            trace.error_code = "QUERY_FAILED" if trace.status == "failed" else None
            self._collect_trace(trace)
            self._write_audit(
                trace=trace,
                query=query,
                resource=effective_collection,
                document_ids=[self._document_id_from_result(result) for result in results],
                success=trace.status == "success",
                error_code=trace.error_code,
            )
            return response
            
        except Exception as e:
            trace.status = "failed"
            trace.error_code = self._error_code(e)
            logger.error("query_knowledge_hub failed: %s", e)
            self._collect_trace(trace)
            self._write_audit(
                trace=trace,
                query=query,
                resource=effective_collection,
                document_ids=[],
                success=False,
                permission_denied=trace.error_code == "PERMISSION_DENIED",
                error_code=trace.error_code,
            )
            # Return error response
            return self._build_error_response(query, effective_collection, str(e))

    def _write_audit(
        self,
        *,
        trace: TraceContext,
        query: str,
        resource: str,
        document_ids: List[str],
        success: bool,
        permission_denied: bool = False,
        error_code: Optional[str] = None,
    ) -> None:
        """Persist an access event without mixing it into debug traces."""

        try:
            AuditLogger(settings=self.settings).write(
                trace_id=trace.trace_id,
                request_id=trace.request_id,
                tenant_id=trace.tenant_id,
                user_id_hash=trace.user_id_hash,
                operation=trace.operation,
                resource=resource,
                tool=TOOL_NAME,
                query=query,
                document_ids=document_ids,
                permission_denied=permission_denied,
                success=success,
                error_code=error_code,
            )
        except OSError:
            logger.error("Failed to write audit event for trace %s", trace.trace_id)

    def _collect_trace(self, trace: TraceContext) -> None:
        """Collect traces while remaining compatible with injected test collectors."""

        try:
            TraceCollector(settings=self.settings).collect(trace)
        except TypeError:
            TraceCollector().collect(trace)

    @staticmethod
    def _document_id_from_result(result: RetrievalResult) -> str:
        metadata = result.metadata if isinstance(result.metadata, dict) else {}
        return str(
            metadata.get("document_id")
            or metadata.get("doc_id")
            or metadata.get("source_doc_id")
            or result.chunk_id
        )

    @classmethod
    def _document_ids_from_response(cls, response: MCPToolResponse) -> List[str]:
        metadata = getattr(response, "metadata", {}) or {}
        values = metadata.get("document_ids", []) if isinstance(metadata, dict) else []
        if not values and isinstance(metadata, dict):
            for result in metadata.get("results", []) or []:
                if isinstance(result, dict):
                    values.append(
                        result.get("document_id")
                        or result.get("doc_id")
                        or result.get("source_doc_id")
                        or result.get("chunk_id")
                    )
        return [str(value) for value in values if value is not None]

    @staticmethod
    def _error_code(error: Exception) -> str:
        message = str(error).lower()
        if any(token in message for token in ("permission", "forbidden", "unauthorized", "access denied")):
            return "PERMISSION_DENIED"
        return "QUERY_FAILED"
    
    def _perform_search(
        self,
        query: str,
        top_k: int,
        trace: Optional[Any] = None,
        request_context: Optional[RequestContext] = None,
    ) -> List[RetrievalResult]:
        """Perform hybrid search.
        
        Args:
            query: Search query.
            top_k: Maximum results.
            trace: Optional TraceContext for observability.
            
        Returns:
            List of RetrievalResult.
        """
        if self._hybrid_search is None:
            raise RuntimeError("HybridSearch not initialized")
        
        # Pull enough hybrid-search candidates for the reranker, then CoreReranker
        # will cap the actual rerank input with candidate_top_k.
        rerank_config = getattr(getattr(self._reranker, "config", None), "candidate_top_k", None)
        candidate_top_k = rerank_config if isinstance(rerank_config, int) and rerank_config > 0 else top_k * 2
        initial_top_k = max(top_k, candidate_top_k) if self.config.enable_rerank else top_k
        security = getattr(self.settings, "security", None)
        acl_config = getattr(security, "acl", None)
        acl_enabled = bool(getattr(acl_config, "enabled", True))
        search_top_k = initial_top_k * 3 if request_context is not None and acl_enabled else initial_top_k
        native_filters = ACLFilter.native_filters(request_context) if request_context and acl_enabled else None

        try:
            try:
                results = self._hybrid_search.search(
                    query=query,
                    top_k=search_top_k,
                    filters=native_filters,
                    trace=trace,
                    return_details=False,
                    request_context=request_context,
                )
            except TypeError as exc:
                if "request_context" not in str(exc) and "unexpected keyword" not in str(exc):
                    raise
                results = self._hybrid_search.search(
                    query=query,
                    top_k=search_top_k,
                    filters=native_filters,
                    trace=trace,
                    return_details=False,
                )
            return results if isinstance(results, list) else results.results
        except Exception as e:
            logger.warning(f"Hybrid search failed: {e}")
            return []

    def _perform_search_compat(
        self,
        query: str,
        top_k: int,
        trace: Optional[Any],
        request_context: Optional[RequestContext],
    ) -> List[RetrievalResult]:
        """Support injected legacy test doubles while keeping the real ACL path."""

        try:
            return self._perform_search(query, top_k, trace, request_context)
        except TypeError as exc:
            if "positional" not in str(exc) and "argument" not in str(exc):
                raise
            return self._perform_search(query, top_k, trace)
    
    def _apply_rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int,
        trace: Optional[Any] = None,
    ) -> List[RetrievalResult]:
        """Apply reranking to search results.
        
        Args:
            query: Original query.
            results: Search results to rerank.
            top_k: Final number of results.
            trace: Optional TraceContext for observability.
            
        Returns:
            Reranked results (or original if reranking fails).
        """
        if self._reranker is None or not self._reranker.is_enabled:
            return results[:top_k]
        
        try:
            rerank_result = self._reranker.rerank(
                query=query,
                results=results,
                top_k=top_k,
                trace=trace,
            )
            
            if rerank_result.used_fallback:
                logger.warning(
                    "Reranker fallback: error_code=%s",
                    rerank_result.error_code or "RERANK_FALLBACK_USED",
                )
            if trace is not None:
                trace.metadata["rerank_metadata"] = {
                    "provider": rerank_result.provider,
                    "model": rerank_result.model,
                    "reranker_type": rerank_result.reranker_type,
                    "input_count": rerank_result.input_count,
                    "output_count": rerank_result.output_count,
                    "latency_ms": rerank_result.latency_ms,
                    "timeout": rerank_result.timeout,
                    "used_fallback": rerank_result.used_fallback,
                    "fallback_reason": rerank_result.error_code or (
                        "fallback_used" if rerank_result.used_fallback else None
                    ),
                    "estimated_cost": rerank_result.estimated_cost,
                    "error_code": rerank_result.error_code,
                    "trace_id": rerank_result.trace_id,
                }

            return rerank_result.results
        except Exception as e:
            logger.warning(f"Reranking failed, using original order: {e}")
            return results[:top_k]

    def _build_contexts_response(
        self,
        *,
        results: List[RetrievalResult],
        query: str,
        collection: str,
        include_sources: bool,
        include_citations: bool,
        trace: Optional[Any],
        response_mode: str = "contexts",
    ) -> MCPToolResponse:
        return build_contexts_response(
            self,
            results=results,
            query=query,
            collection=collection,
            include_sources=include_sources,
            include_citations=include_citations,
            trace=trace,
            response_mode=response_mode,
        )

    def _build_answer_response(
        self,
        query: str,
        results: List[RetrievalResult],
        collection: str,
        answer_style: str,
        language: str,
        include_sources: bool,
        include_citations: bool,
        trace: Optional[Any],
        request_context: Optional[RequestContext] = None,
    ) -> MCPToolResponse:
        return build_answer_response(
            self,
            query,
            results,
            collection,
            answer_style,
            language,
            include_sources,
            include_citations,
            trace,
            request_context,
        )

    def _get_answer_generator(self) -> AnswerGenerator:
        if self._answer_generator is None:
            answer_settings = self._answer_generation_settings()
            self._answer_generator = AnswerGenerator(
                settings=self.settings,
                timeout_seconds=getattr(answer_settings, "timeout_seconds", 20.0),
            )
        return self._answer_generator

    def _get_claim_extractor(self) -> ClaimExtractor:
        if self._claim_extractor is None:
            settings = getattr(getattr(self.settings, "response", None), "claim_extraction", None)
            provider = str(getattr(settings, "provider", "rule_based")).lower()
            if provider == "noop" or not bool(getattr(settings, "enabled", True)):
                self._claim_extractor = NoopClaimExtractor()
            else:
                self._claim_extractor = RuleBasedClaimExtractor(
                    max_claims=getattr(settings, "max_claims", 20)
                )
        return self._claim_extractor

    def _get_citation_verifier(self) -> CitationVerifier:
        if self._citation_verifier is None:
            settings = getattr(getattr(self.settings, "response", None), "citation_verification", None)
            self._citation_verifier = CitationVerifier(
                min_support_score=getattr(settings, "min_support_score", 0.35)
            )
        return self._citation_verifier

    def _get_refusal_policy(self) -> RefusalPolicy:
        if self._refusal_policy is None:
            settings = getattr(getattr(self.settings, "response", None), "refusal", None)
            self._refusal_policy = RefusalPolicy(
                RefusalPolicyConfig(
                    enabled=bool(getattr(settings, "enabled", True)),
                    refuse_on_no_context=bool(getattr(settings, "refuse_on_no_context", True)),
                    refuse_on_low_score=bool(getattr(settings, "refuse_on_low_score", True)),
                    refuse_on_no_valid_citation=bool(
                        getattr(settings, "refuse_on_no_valid_citation", True)
                    ),
                    refuse_on_prompt_injection=bool(
                        getattr(settings, "refuse_on_prompt_injection", True)
                    ),
                    refuse_on_unsupported_claims=bool(
                        getattr(settings, "refuse_on_unsupported_claims", True)
                    ),
                    low_score_threshold=float(getattr(settings, "low_score_threshold", 0.2)),
                    max_unsupported_claim_ratio=float(
                        getattr(settings, "max_unsupported_claim_ratio", 0.35)
                    ),
                    min_citation_coverage=float(getattr(settings, "min_citation_coverage", 0.5)),
                )
            )
        return self._refusal_policy

    def _get_source_conflict_detector(self) -> SourceConflictDetector:
        if self._source_conflict_detector is None:
            self._source_conflict_detector = SourceConflictDetector()
        return self._source_conflict_detector

    def _get_confidence_scorer(self) -> AnswerConfidenceScorer:
        if self._confidence_scorer is None:
            settings = getattr(getattr(self.settings, "response", None), "confidence", None)
            self._confidence_scorer = AnswerConfidenceScorer(
                high_threshold=getattr(settings, "high_threshold", 0.75),
                medium_threshold=getattr(settings, "medium_threshold", 0.45),
            )
        return self._confidence_scorer

    def _get_prompt_injection_detector(self) -> PromptInjectionDetector:
        if self._prompt_injection_detector is None:
            self._prompt_injection_detector = PromptInjectionDetector()
        return self._prompt_injection_detector

    def _answer_generation_settings(self) -> Any:
        response_settings = getattr(self.settings, "response", None)
        return getattr(response_settings, "answer_generation", None) or type(
            "AnswerSettings",
            (),
            {
                "enabled": True,
                "default_mode": "contexts",
                "min_contexts": 1,
                "min_score": 0.2,
                "max_context_chars": 8000,
                "default_answer_style": "concise",
                "timeout_seconds": 20.0,
                "hallucination_guard": type("GuardSettings", (), {"enabled": True})(),
            },
        )()

    def _record_mode_trace(self, trace: Optional[Any], **metadata: Any) -> None:
        if trace is None:
            return
        trace.metadata.update(metadata)
        if hasattr(trace, "record_stage"):
            trace.record_stage("response_mode", metadata)

    def _format_answer_content(self, payload: Dict[str, Any]) -> str:
        return format_answer_content(payload)

    def _no_results_answer(self, query: str, language: str) -> str:
        return no_results_answer(query, language)

    def _insufficient_answer(
        self,
        contexts: list[Any],
        query: str,
        language: str,
    ) -> str:
        return insufficient_answer(contexts, query, language)

    def _answer_generation_disabled_answer(
        self,
        contexts: list[Any],
        query: str,
        language: str,
    ) -> str:
        return answer_generation_disabled_answer(contexts, query, language)

    def _answer_generation_failed_answer(
        self,
        contexts: list[Any],
        query: str,
        language: str,
    ) -> str:
        return answer_generation_failed_answer(contexts, query, language)

    def _context_summary(self, prefix: str, contexts: list[Any]) -> str:
        return context_summary(prefix, contexts)

    def _source_dicts(self, contexts: list[Any]) -> list[dict[str, Any]]:
        return source_dicts(contexts)

    @staticmethod
    def _normalize_mode(mode: str) -> str:
        return mode if mode in {"contexts", "answer", "page"} else "contexts"

    @staticmethod
    def _normalize_answer_style(answer_style: str) -> str:
        return answer_style if answer_style in {"concise", "detailed", "bullet"} else "concise"

    @staticmethod
    def _normalize_language(language: str) -> str:
        return language if language in {"auto", "zh", "en"} else "auto"

    @staticmethod
    def _use_english(query: str, language: str) -> bool:
        return use_english(query, language)

    @staticmethod
    def _dedupe(items: list[str]) -> list[str]:
        return dedupe(items)
    
    def _build_error_response(
        self,
        query: str,
        collection: str,
        error_message: str,
    ) -> MCPToolResponse:
        return build_error_response(query, collection, error_message)


# Module-level tool instance (lazy-initialized)
_tool_instance: Optional[QueryKnowledgeHubTool] = None


def get_tool_instance(settings: Optional[Settings] = None) -> QueryKnowledgeHubTool:
    """Get or create the tool instance.
    
    Args:
        settings: Optional settings to use for initialization.
        
    Returns:
        QueryKnowledgeHubTool instance.
    """
    global _tool_instance
    if _tool_instance is None:
        _tool_instance = QueryKnowledgeHubTool(settings=settings)
    return _tool_instance


async def query_knowledge_hub_handler(
    query: str,
    top_k: int = 5,
    collection: Optional[str] = None,
    mode: str = "contexts",
    answer_style: str = "concise",
    language: str = "auto",
    include_sources: bool = True,
    include_citations: bool = True,
    context: Optional[RequestContext] = None,
    authorization: Optional[str] = None,
) -> types.CallToolResult:
    """Handler function for MCP tool registration.
    
    This function is registered with the ProtocolHandler and called
    when the MCP client invokes the query_knowledge_hub tool.
    
    Supports multimodal responses - if search results contain images,
    the response will include ImageContent blocks alongside TextContent.
    
    Args:
        query: Search query string.
        top_k: Maximum number of results.
        collection: Optional collection name.
        
    Returns:
        MCP CallToolResult with content blocks (text and optionally images).
    """
    tool = get_tool_instance()
    
    try:
        response = await tool.execute(
            query=query,
            top_k=top_k,
            collection=collection,
            mode=mode,
            answer_style=answer_style,
            language=language,
            include_sources=include_sources,
            include_citations=include_citations,
            context=context,
            authorization=authorization,
        )
        
        # Use to_mcp_content() which handles multimodal (text + images)
        content_blocks = response.to_mcp_content()
        
        return types.CallToolResult(
            content=content_blocks,
            isError=response.is_empty and "error" in response.metadata,
        )
        
    except ValueError as e:
        # Invalid parameters
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=invalid_parameters_message(e),
                )
            ],
            isError=True,
        )
    except Exception as e:
        # Internal error
        logger.exception(f"query_knowledge_hub handler error: {e}")
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=internal_error_message("查询处理"),
                )
            ],
            isError=True,
        )


def register_tool(protocol_handler) -> None:
    """Register query_knowledge_hub tool with the protocol handler.
    
    Args:
        protocol_handler: ProtocolHandler instance to register with.
    """
    protocol_handler.register_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        input_schema=TOOL_INPUT_SCHEMA,
        handler=query_knowledge_hub_handler,
    )
    logger.info(f"Registered MCP tool: {TOOL_NAME}")
