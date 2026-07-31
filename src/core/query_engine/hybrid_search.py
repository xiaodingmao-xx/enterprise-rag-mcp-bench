"""Hybrid Search Engine orchestrating Dense + Sparse retrieval with RRF Fusion.

This module implements the HybridSearch class that combines:
1. QueryProcessor: Preprocess queries and extract keywords/filters
2. DenseRetriever: Semantic search using embeddings
3. SparseRetriever: Keyword search using BM25
4. RRFFusion: Combine results using Reciprocal Rank Fusion

Design Principles:
- Graceful Degradation: If one retrieval path fails, fall back to the other
- Pluggable: All components injected via constructor for testability
- Observable: TraceContext integration for debugging and monitoring
- Config-Driven: Top-k and other parameters read from settings
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from src.core.types import ProcessedQuery, RetrievalResult
from src.core.query_engine.retrieval_filter import RetrievalFilter, validate_retrieval_filter
from src.core.query_engine.query_rewriter import (
    LLMQueryRewriter,
    NoopQueryRewriter,
    QueryRewriter,
    RuleBasedQueryRewriter,
    build_llm_rewrite_fn,
)
from src.core.query_engine.score_booster import ScoreBooster, ScoreBoostConfig
from src.observability.redaction import redact_text
from src.security.acl_filter import ACLFilter
from src.security.context import RequestContext

if TYPE_CHECKING:
    from src.core.query_engine.dense_retriever import DenseRetriever
    from src.core.query_engine.fusion import RRFFusion
    from src.core.query_engine.query_processor import QueryProcessor
    from src.core.query_engine.sparse_retriever import SparseRetriever
    from src.core.query_engine.vision_retriever import VisionRetriever
    from src.core.settings import Settings

logger = logging.getLogger(__name__)


def _snapshot_results(
    results: Optional[List[RetrievalResult]],
) -> List[Dict[str, Any]]:
    """Create a serialisable snapshot of retrieval results for trace storage.

    Args:
        results: List of RetrievalResult objects.

    Returns:
        List of dicts with chunk_id, score, and a bounded redacted preview.
    """
    if not results:
        return []
    return [
        {
            "chunk_id": r.chunk_id,
            "score": round(r.score, 4),
            "redacted_preview": redact_text(r.text or "", max_length=256),
            "source": r.metadata.get("source_path", r.metadata.get("source", "")),
        }
        for r in results
    ]


@dataclass
class HybridSearchConfig:
    """Configuration for HybridSearch.
    
    Attributes:
        dense_top_k: Number of results from dense retrieval
        sparse_top_k: Number of results from sparse retrieval
        fusion_top_k: Final number of results after fusion
        enable_dense: Whether to use dense retrieval
        enable_sparse: Whether to use sparse retrieval
        parallel_retrieval: Whether to run retrievals in parallel
        metadata_filter_post: Apply metadata filters after fusion (fallback)
    """
    dense_top_k: int = 20
    sparse_top_k: int = 20
    vision_top_k: int = 20
    fusion_top_k: int = 10
    enable_dense: bool = True
    enable_sparse: bool = True
    enable_vision: bool = False
    vision_weight: float = 0.5
    parallel_retrieval: bool = True
    metadata_filter_post: bool = True


@dataclass
class HybridSearchResult:
    """Result of a hybrid search operation.
    
    Attributes:
        results: Final ranked list of RetrievalResults
        dense_results: Results from dense retrieval (for debugging)
        sparse_results: Results from sparse retrieval (for debugging)
        dense_error: Error message if dense retrieval failed
        sparse_error: Error message if sparse retrieval failed
        used_fallback: Whether fallback mode was used
        processed_query: The processed query (for debugging)
    """
    results: List[RetrievalResult] = field(default_factory=list)
    dense_results: Optional[List[RetrievalResult]] = None
    sparse_results: Optional[List[RetrievalResult]] = None
    vision_results: Optional[List[RetrievalResult]] = None
    dense_error: Optional[str] = None
    sparse_error: Optional[str] = None
    vision_error: Optional[str] = None
    used_fallback: bool = False
    processed_query: Optional[ProcessedQuery] = None


class HybridSearch:
    """Hybrid Search Engine combining Dense and Sparse retrieval.
    
    This class orchestrates the complete hybrid search flow:
    1. Query Processing: Extract keywords and filters from raw query
    2. Parallel Retrieval: Run Dense and Sparse retrievers concurrently
    3. Fusion: Combine results using RRF algorithm
    4. Post-Filtering: Apply metadata filters if specified
    
    Design Principles Applied:
    - Graceful Degradation: If one path fails, use results from the other
    - Pluggable: All components via dependency injection
    - Observable: TraceContext support for debugging
    - Config-Driven: All parameters from settings
    
    Example:
        >>> # Initialize components
        >>> query_processor = QueryProcessor()
        >>> dense_retriever = DenseRetriever(settings, embedding_client, vector_store)
        >>> sparse_retriever = SparseRetriever(settings, bm25_indexer, vector_store)
        >>> fusion = RRFFusion(k=60)
        >>> 
        >>> # Create HybridSearch
        >>> hybrid = HybridSearch(
        ...     settings=settings,
        ...     query_processor=query_processor,
        ...     dense_retriever=dense_retriever,
        ...     sparse_retriever=sparse_retriever,
        ...     fusion=fusion
        ... )
        >>> 
        >>> # Search
        >>> results = hybrid.search("如何配置 Azure OpenAI？", top_k=10)
    """
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        query_processor: Optional[QueryProcessor] = None,
        dense_retriever: Optional[DenseRetriever] = None,
        sparse_retriever: Optional[SparseRetriever] = None,
        vision_retriever: Optional[VisionRetriever] = None,
        fusion: Optional[RRFFusion] = None,
        config: Optional[HybridSearchConfig] = None,
        query_rewriter: Optional[QueryRewriter] = None,
        score_booster: Optional[ScoreBooster] = None,
    ) -> None:
        """Initialize HybridSearch with components.
        
        Args:
            settings: Application settings for extracting configuration.
            query_processor: QueryProcessor for preprocessing queries.
            dense_retriever: DenseRetriever for semantic search.
            sparse_retriever: SparseRetriever for keyword search.
            fusion: RRFFusion for combining results.
            config: Optional HybridSearchConfig. If not provided, extracted from settings.
        
        Note:
            At least one of dense_retriever or sparse_retriever must be provided
            for search to function. The search will gracefully degrade if one
            is unavailable or fails.
        """
        self.query_processor = query_processor
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.vision_retriever = vision_retriever
        self.fusion = fusion
        self.settings = settings
        
        # Extract config from settings or use provided/default
        self.config = config or self._extract_config(settings)
        self.query_rewriter = query_rewriter or self._build_query_rewriter(settings)
        self.score_booster = score_booster or self._build_score_booster(settings)
        
        logger.info(
            f"HybridSearch initialized: dense={self.dense_retriever is not None}, "
            f"sparse={self.sparse_retriever is not None}, "
            f"vision={self.vision_retriever is not None}, "
            f"config={self.config}"
        )
    
    def _extract_config(self, settings: Optional[Settings]) -> HybridSearchConfig:
        """Extract HybridSearchConfig from Settings.
        
        Args:
            settings: Application settings object.
            
        Returns:
            HybridSearchConfig with values from settings or defaults.
        """
        if settings is None:
            return HybridSearchConfig()
        
        retrieval_config = getattr(settings, 'retrieval', None)
        if retrieval_config is None:
            return HybridSearchConfig()
        
        return HybridSearchConfig(
            dense_top_k=getattr(retrieval_config, 'dense_top_k', 20),
            sparse_top_k=getattr(retrieval_config, 'sparse_top_k', 20),
            vision_top_k=getattr(
                getattr(settings, "vision_embedding", None),
                "retrieval_top_k",
                20,
            ),
            fusion_top_k=getattr(retrieval_config, 'fusion_top_k', 10),
            enable_dense=True,
            enable_sparse=True,
            enable_vision=bool(
                getattr(getattr(settings, "vision_embedding", None), "enabled", False)
            ),
            vision_weight=float(
                getattr(
                    getattr(settings, "vision_embedding", None),
                    "retrieval_weight",
                    0.5,
                )
            ),
            parallel_retrieval=True,
            metadata_filter_post=True,
        )
    
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        trace: Optional[Any] = None,
        return_details: bool = False,
        request_context: Optional[RequestContext] = None,
    ) -> List[RetrievalResult] | HybridSearchResult:
        """Perform hybrid search combining Dense and Sparse retrieval.
        
        Args:
            query: The search query string.
            top_k: Maximum number of results to return. If None, uses config.fusion_top_k.
            filters: Optional metadata filters (e.g., {"collection": "docs"}).
            trace: Optional TraceContext for observability.
            return_details: If True, return HybridSearchResult with debug info.
        
        Returns:
            If return_details=False: List of RetrievalResult sorted by relevance.
            If return_details=True: HybridSearchResult with full details.
        
        Raises:
            ValueError: If query is empty or invalid.
            RuntimeError: If both retrievers fail or are unavailable.
        
        Example:
            >>> results = hybrid.search("Azure configuration", top_k=5)
            >>> for r in results:
            ...     print(f"[{r.score:.4f}] {r.chunk_id}: {r.text[:50]}...")
        """
        # Validate query
        if not query or not query.strip():
            raise ValueError("Query cannot be empty or whitespace-only")
        
        effective_top_k = top_k if top_k is not None else self.config.fusion_top_k
        
        logger.debug(f"HybridSearch: query='{query[:50]}...', top_k={effective_top_k}")
        
        retrieval_filter: Optional[RetrievalFilter] = None
        legacy_filters = filters
        if isinstance(filters, RetrievalFilter):
            retrieval_filter = filters
        elif isinstance(filters, dict) and any(key in RetrievalFilter.__dataclass_fields__ for key in filters):
            retrieval_filter = validate_retrieval_filter(filters)
            legacy_filters = retrieval_filter.to_metadata_filter()
        if request_context is not None and retrieval_filter is not None:
            retrieval_filter = retrieval_filter.merge_with_request_context(request_context)
            legacy_filters = retrieval_filter.to_metadata_filter()

        rewrite_result = self.query_rewriter.rewrite(query)
        effective_query = rewrite_result.rewritten_query or query
        if trace is not None and rewrite_result.rewrite_strategy != "noop":
            trace.record_stage("query_rewrite", rewrite_result.__dict__, elapsed_ms=rewrite_result.latency_ms)

        # Step 1: Process query
        _t0 = time.perf_counter()
        generated_queries = list(dict.fromkeys(rewrite_result.generated_queries or [effective_query]))
        # Keep dense retrieval single-query for cost control, while allowing
        # sparse token extraction to benefit from simple multi-query expansion.
        processed_query = self._process_query(" ".join(generated_queries))
        processed_query.original_query = effective_query
        processed_query.expanded_terms = generated_queries[1:]
        _elapsed = (time.perf_counter() - _t0) * 1000.0
        if trace is not None:
            trace.record_stage("query_processing", {
                "method": "query_processor",
                "original_query": query,
                "generated_queries": generated_queries,
                "keywords": processed_query.keywords,
            }, elapsed_ms=_elapsed)
        
        # Merge explicit filters with query-extracted filters
        merged_filters = self._merge_filters(processed_query.filters, legacy_filters)
        if request_context is not None:
            # Enforce the tenant boundary even when HybridSearch is called
            # directly rather than through query_knowledge_hub.
            merged_filters.update(ACLFilter.native_filters(request_context))
        
        # Step 2: Run retrievals
        dense_results, sparse_results, dense_error, sparse_error = self._run_retrievals(
            processed_query=processed_query,
            filters=merged_filters,
            trace=trace,
        )
        vision_results, vision_error = self._run_vision_retrieval(
            query=processed_query.original_query,
            filters=merged_filters,
            trace=trace,
        )

        # Tenant is applied in the dense backend where supported; user/role/
        # department ACLs are enforced here before fusion and reranking.
        if request_context is not None:
            acl_filter = ACLFilter()
            dense_acl = acl_filter.filter_results(
                dense_results or [], request_context, overfetch_limit=self.config.dense_top_k
            )
            sparse_acl = acl_filter.filter_results(
                sparse_results or [], request_context, overfetch_limit=self.config.sparse_top_k
            )
            vision_acl = acl_filter.filter_results(
                vision_results or [], request_context, overfetch_limit=self.config.vision_top_k
            )
            dense_results = dense_acl.results
            sparse_results = sparse_acl.results
            vision_results = vision_acl.results
            if trace is not None:
                trace.record_stage("acl_filter", {
                    "method": "tenant_pre_filter_plus_acl_post_filter",
                    "dense_input": dense_acl.input_count,
                    "dense_allowed": dense_acl.filtered_count,
                    "sparse_input": sparse_acl.input_count,
                    "sparse_allowed": sparse_acl.filtered_count,
                    "vision_input": vision_acl.input_count,
                    "vision_allowed": vision_acl.filtered_count,
                    "post_filter": True,
                    "potential_recall_loss": (
                        dense_acl.potential_recall_loss
                        or sparse_acl.potential_recall_loss
                        or vision_acl.potential_recall_loss
                    ),
                })

        if retrieval_filter is not None:
            dense_results = [result for result in (dense_results or []) if retrieval_filter.matches(result.metadata)]
            sparse_results = [result for result in (sparse_results or []) if retrieval_filter.matches(result.metadata)]
            vision_results = [result for result in (vision_results or []) if retrieval_filter.matches(result.metadata)]

        # Step 3: Handle fallback scenarios
        enabled_vision = self.config.enable_vision and self.vision_retriever is not None
        used_fallback = bool(dense_error or sparse_error or (enabled_vision and vision_error))
        if dense_error and sparse_error and (not enabled_vision or vision_error):
            if not enabled_vision:
                raise RuntimeError(
                    "Both retrieval paths failed. "
                    f"Dense error: {dense_error}. Sparse error: {sparse_error}"
                )
            raise RuntimeError(
                "All configured retrieval paths failed. "
                f"Dense error: {dense_error}. Sparse error: {sparse_error}. "
                f"Vision error: {vision_error}"
            )
        if not dense_results and not sparse_results and not vision_results:
            fused_results = []
        else:
            fused_results = self._fuse_results(
                dense_results=dense_results or [],
                sparse_results=sparse_results or [],
                vision_results=vision_results or [],
                top_k=effective_top_k,
                trace=trace,
            )

        # Step 5: Apply post-fusion metadata filters (if any)
        if merged_filters and self.config.metadata_filter_post:
            fused_results = self._apply_metadata_filters(fused_results, merged_filters)
        if retrieval_filter is not None:
            fused_results = [result for result in fused_results if retrieval_filter.matches(result.metadata)]

        fused_results = self.score_booster.apply(query, fused_results)
        final_results = fused_results[:effective_top_k]

        logger.debug(f"HybridSearch: returning {len(final_results)} results")
        if return_details:
            return HybridSearchResult(
                results=final_results,
                dense_results=dense_results,
                sparse_results=sparse_results,
                vision_results=vision_results,
                dense_error=dense_error,
                sparse_error=sparse_error,
                vision_error=vision_error,
                used_fallback=used_fallback,
                processed_query=processed_query,
            )
        return final_results

    @staticmethod
    def _build_query_rewriter(settings: Optional[Settings]) -> QueryRewriter:
        retrieval = getattr(settings, "retrieval", None) if settings is not None else None
        config = getattr(retrieval, "query_rewrite", {}) or {}
        if not isinstance(config, dict) or config.get("enabled") is not True:
            return NoopQueryRewriter()

        provider = str(config.get("provider", "noop")).strip().lower()
        if provider == "rule_based":
            return RuleBasedQueryRewriter(
                synonyms=config.get("synonyms", {}),
                abbreviations=config.get("abbreviations", {}),
                max_generated_queries=config.get("max_generated_queries", 3),
            )
        if provider == "llm" and settings is not None:
            from src.libs.llm.llm_factory import LLMFactory

            token_budget = int(config.get("token_budget", 512))
            llm = LLMFactory.create(settings)
            return LLMQueryRewriter(
                rewrite_fn=build_llm_rewrite_fn(
                    llm,
                    token_budget=token_budget,
                ),
                timeout_seconds=float(config.get("timeout_seconds", 3.0)),
                token_budget=token_budget,
            )
        return NoopQueryRewriter()

    @staticmethod
    def _build_score_booster(settings: Optional[Settings]) -> ScoreBooster:
        retrieval = getattr(settings, "retrieval", None) if settings is not None else None
        config = getattr(retrieval, "boosting", {}) or {}
        if not isinstance(config, dict):
            return ScoreBooster()
        return ScoreBooster(
            ScoreBoostConfig(
                enabled=bool(config.get("enabled", False)),
                title_boost=float(config.get("title_boost", 1.20)),
                heading_boost=float(config.get("heading_boost", 1.15)),
                tag_boost=float(config.get("tag_boost", 1.10)),
                exact_phrase_boost=float(config.get("exact_phrase_boost", 1.25)),
                source_type_boost={str(key): float(value) for key, value in (config.get("source_type_boost", {}) or {}).items()},
            )
        )

    def _process_query(self, query: str) -> ProcessedQuery:
        """Process raw query using QueryProcessor.
        
        Args:
            query: Raw query string.
            
        Returns:
            ProcessedQuery with keywords and filters.
        """
        if self.query_processor is None:
            # Fallback: create basic ProcessedQuery
            logger.warning("No QueryProcessor configured, using basic tokenization")
            keywords = query.split()
            return ProcessedQuery(
                original_query=query,
                keywords=keywords,
                filters={},
            )
        
        return self.query_processor.process(query)
    
    def _merge_filters(
        self,
        query_filters: Dict[str, Any],
        explicit_filters: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Merge query-extracted filters with explicit filters.
        
        Explicit filters take precedence over query-extracted filters.
        
        Args:
            query_filters: Filters extracted from query by QueryProcessor.
            explicit_filters: Filters passed explicitly to search().
            
        Returns:
            Merged filter dictionary.
        """
        merged = query_filters.copy() if query_filters else {}
        if explicit_filters:
            merged.update(explicit_filters)
        return merged
    
    def _run_retrievals(
        self,
        processed_query: ProcessedQuery,
        filters: Optional[Dict[str, Any]],
        trace: Optional[Any],
    ) -> Tuple[
        Optional[List[RetrievalResult]],
        Optional[List[RetrievalResult]],
        Optional[str],
        Optional[str],
    ]:
        """Run Dense and Sparse retrievals.
        
        Runs in parallel if configured, otherwise sequentially.
        
        Args:
            processed_query: The processed query with keywords.
            filters: Merged filters to apply.
            trace: Optional TraceContext.
            
        Returns:
            Tuple of (dense_results, sparse_results, dense_error, sparse_error).
        """
        dense_results: Optional[List[RetrievalResult]] = None
        sparse_results: Optional[List[RetrievalResult]] = None
        dense_error: Optional[str] = None
        sparse_error: Optional[str] = None
        
        # Determine what to run
        run_dense = (
            self.config.enable_dense 
            and self.dense_retriever is not None
        )
        run_sparse = (
            self.config.enable_sparse 
            and self.sparse_retriever is not None
            and processed_query.keywords  # Need keywords for sparse
        )
        
        if not run_dense and not run_sparse:
            # Nothing to run
            if self.dense_retriever is None and self.sparse_retriever is None:
                dense_error = "No retriever configured"
                sparse_error = "No retriever configured"
            return dense_results, sparse_results, dense_error, sparse_error
        
        if self.config.parallel_retrieval and run_dense and run_sparse:
            # Run in parallel
            dense_results, sparse_results, dense_error, sparse_error = (
                self._run_parallel_retrievals(processed_query, filters, trace)
            )
        else:
            # Run sequentially
            if run_dense:
                dense_results, dense_error = self._run_dense_retrieval(
                    processed_query.original_query, filters, trace
                )
            
            if run_sparse:
                sparse_results, sparse_error = self._run_sparse_retrieval(
                    processed_query.keywords, filters, trace
                )
        
        return dense_results, sparse_results, dense_error, sparse_error
    
    def _run_parallel_retrievals(
        self,
        processed_query: ProcessedQuery,
        filters: Optional[Dict[str, Any]],
        trace: Optional[Any],
    ) -> Tuple[
        Optional[List[RetrievalResult]],
        Optional[List[RetrievalResult]],
        Optional[str],
        Optional[str],
    ]:
        """Run Dense and Sparse retrievals in parallel using ThreadPoolExecutor.
        
        Args:
            processed_query: The processed query.
            filters: Filters to apply.
            trace: Optional TraceContext.
            
        Returns:
            Tuple of (dense_results, sparse_results, dense_error, sparse_error).
        """
        dense_results: Optional[List[RetrievalResult]] = None
        sparse_results: Optional[List[RetrievalResult]] = None
        dense_error: Optional[str] = None
        sparse_error: Optional[str] = None
        
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {}
            
            # Submit dense retrieval
            futures['dense'] = executor.submit(
                self._run_dense_retrieval,
                processed_query.original_query,
                filters,
                trace,
            )
            
            # Submit sparse retrieval
            futures['sparse'] = executor.submit(
                self._run_sparse_retrieval,
                processed_query.keywords,
                filters,
                trace,
            )
            
            # Collect results
            for name, future in futures.items():
                try:
                    results, error = future.result(timeout=30)
                    if name == 'dense':
                        dense_results = results
                        dense_error = error
                    else:
                        sparse_results = results
                        sparse_error = error
                except Exception as e:
                    error_msg = f"{name} retrieval failed with exception: {e}"
                    logger.error(error_msg)
                    if name == 'dense':
                        dense_error = error_msg
                    else:
                        sparse_error = error_msg
        
        return dense_results, sparse_results, dense_error, sparse_error
    
    def _run_dense_retrieval(
        self,
        query: str,
        filters: Optional[Dict[str, Any]],
        trace: Optional[Any],
    ) -> Tuple[Optional[List[RetrievalResult]], Optional[str]]:
        """Run dense retrieval with error handling.
        
        Args:
            query: Original query string.
            filters: Filters to apply.
            trace: Optional TraceContext.
            
        Returns:
            Tuple of (results, error). If successful, error is None.
        """
        if self.dense_retriever is None:
            return None, "Dense retriever not configured"
        
        try:
            _t0 = time.perf_counter()
            results = self.dense_retriever.retrieve(
                query=query,
                top_k=self.config.dense_top_k,
                filters=filters,
                trace=trace,
            )
            _elapsed = (time.perf_counter() - _t0) * 1000.0
            if trace is not None:
                trace.record_stage("dense_retrieval", {
                    "method": "dense",
                    "provider": getattr(self.dense_retriever, 'provider_name', 'unknown'),
                    "top_k": self.config.dense_top_k,
                    "result_count": len(results) if results else 0,
                    "chunks": _snapshot_results(results),
                }, elapsed_ms=_elapsed)
            return results, None
        except Exception as e:
            error_msg = f"Dense retrieval error: {e}"
            logger.error(error_msg)
            if trace is not None:
                trace.record_stage("dense_retrieval", {
                    "method": "dense",
                    "error": error_msg,
                    "result_count": 0,
                })
            return None, error_msg
    
    def _run_sparse_retrieval(
        self,
        keywords: List[str],
        filters: Optional[Dict[str, Any]],
        trace: Optional[Any],
    ) -> Tuple[Optional[List[RetrievalResult]], Optional[str]]:
        """Run sparse retrieval with error handling.
        
        Args:
            keywords: List of keywords from QueryProcessor.
            filters: Filters to apply.
            trace: Optional TraceContext.
            
        Returns:
            Tuple of (results, error). If successful, error is None.
        """
        if self.sparse_retriever is None:
            return None, "Sparse retriever not configured"
        
        if not keywords:
            return [], None  # No keywords, return empty (not an error)
        
        try:
            # Extract collection from filters if present
            collection = filters.get('collection') if filters else None
            
            _t0 = time.perf_counter()
            try:
                results = self.sparse_retriever.retrieve(
                    keywords=keywords,
                    top_k=self.config.sparse_top_k,
                    collection=collection,
                    trace=trace,
                    filters=filters,
                )
            except TypeError as exc:
                if "filter" not in str(exc).lower() and "unexpected keyword" not in str(exc).lower():
                    raise
                results = self.sparse_retriever.retrieve(
                    keywords=keywords,
                    top_k=self.config.sparse_top_k,
                    collection=collection,
                    trace=trace,
                )
            _elapsed = (time.perf_counter() - _t0) * 1000.0
            if trace is not None:
                trace.record_stage("sparse_retrieval", {
                    "method": "bm25",
                    "keyword_count": len(keywords),
                    "top_k": self.config.sparse_top_k,
                    "result_count": len(results) if results else 0,
                    "chunks": _snapshot_results(results),
                }, elapsed_ms=_elapsed)
            return results, None
        except Exception as e:
            error_msg = f"Sparse retrieval error: {e}"
            logger.error(error_msg)
            return None, error_msg

    def _run_vision_retrieval(
        self,
        query: str,
        filters: Optional[Dict[str, Any]],
        trace: Optional[Any],
    ) -> Tuple[Optional[List[RetrievalResult]], Optional[str]]:
        """Run the optional joint text-image retrieval route."""
        if not self.config.enable_vision or self.vision_retriever is None:
            return None, None
        try:
            _t0 = time.perf_counter()
            results = self.vision_retriever.retrieve(
                query_text=query,
                top_k=self.config.vision_top_k,
                filters=filters,
                trace=trace,
            )
            _elapsed = (time.perf_counter() - _t0) * 1000.0
            if trace is not None:
                trace.record_stage(
                    "vision_retrieval",
                    {
                        "method": "joint_embedding",
                        "top_k": self.config.vision_top_k,
                        "result_count": len(results),
                        "chunks": _snapshot_results(results),
                    },
                    elapsed_ms=_elapsed,
                )
            return results, None
        except Exception as exc:
            error_msg = f"Vision retrieval error: {exc}"
            logger.error(error_msg)
            if trace is not None:
                trace.record_stage(
                    "vision_retrieval",
                    {
                        "method": "joint_embedding",
                        "error": error_msg,
                        "result_count": 0,
                    },
                )
            return None, error_msg
    
    def _fuse_results(
        self,
        dense_results: List[RetrievalResult],
        sparse_results: List[RetrievalResult],
        vision_results: List[RetrievalResult],
        top_k: int,
        trace: Optional[Any],
    ) -> List[RetrievalResult]:
        """Fuse Dense and Sparse results using RRF.
        
        Args:
            dense_results: Results from dense retrieval.
            sparse_results: Results from sparse retrieval.
            top_k: Number of results to return after fusion.
            trace: Optional TraceContext.
            
        Returns:
            Fused and ranked list of RetrievalResults.
        """
        if self.fusion is None:
            # Fallback: interleave results (simple round-robin)
            logger.warning("No fusion configured, using simple interleave")
            interleaved = self._interleave_results(
                dense_results,
                sparse_results,
                top_k,
            )
            seen = {result.chunk_id for result in interleaved}
            for result in vision_results:
                if result.chunk_id not in seen and len(interleaved) < top_k:
                    interleaved.append(result)
                    seen.add(result.chunk_id)
            return interleaved
        
        # Preserve the legacy two-route fusion contract when vision is absent.
        # Several integrations provide a compatible ``fuse`` implementation
        # without the newer weighted extension.
        if not vision_results and dense_results and sparse_results:
            _t0 = time.perf_counter()
            fused = self.fusion.fuse(
                ranking_lists=[dense_results, sparse_results],
                top_k=top_k,
                trace=trace,
            )
            if trace is not None:
                trace.record_stage(
                    "fusion",
                    {
                        "method": "rrf",
                        "input_lists": 2,
                        "weights": [1.0, 1.0],
                        "top_k": top_k,
                        "result_count": len(fused),
                        "chunks": _snapshot_results(fused),
                    },
                    elapsed_ms=(time.perf_counter() - _t0) * 1000.0,
                )
            return fused

        # Build ranking lists for weighted three-route RRF.
        ranking_lists: List[List[RetrievalResult]] = []
        weights: List[float] = []
        if dense_results:
            ranking_lists.append(dense_results)
            weights.append(1.0)
        if sparse_results:
            ranking_lists.append(sparse_results)
            weights.append(1.0)
        if vision_results:
            ranking_lists.append(vision_results)
            weights.append(self.config.vision_weight)
        
        if not ranking_lists:
            return []
        
        if len(ranking_lists) == 1:
            # Only one source, no fusion needed
            return ranking_lists[0][:top_k]
        
        _t0 = time.perf_counter()
        fused = self.fusion.fuse_with_weights(
            ranking_lists=ranking_lists,
            weights=weights,
            top_k=top_k,
            trace=trace,
        )
        _elapsed = (time.perf_counter() - _t0) * 1000.0
        if trace is not None:
            trace.record_stage("fusion", {
                "method": "rrf",
                "input_lists": len(ranking_lists),
                "weights": weights,
                "top_k": top_k,
                "result_count": len(fused),
                "chunks": _snapshot_results(fused),
            }, elapsed_ms=_elapsed)
        return fused
    
    def _interleave_results(
        self,
        dense_results: List[RetrievalResult],
        sparse_results: List[RetrievalResult],
        top_k: int,
    ) -> List[RetrievalResult]:
        """Simple interleave fallback when no fusion is configured.
        
        Args:
            dense_results: Results from dense retrieval.
            sparse_results: Results from sparse retrieval.
            top_k: Maximum results to return.
            
        Returns:
            Interleaved results, deduped by chunk_id.
        """
        seen_ids = set()
        interleaved = []
        
        d_idx, s_idx = 0, 0
        while len(interleaved) < top_k and (d_idx < len(dense_results) or s_idx < len(sparse_results)):
            # Alternate between dense and sparse
            if d_idx < len(dense_results):
                r = dense_results[d_idx]
                d_idx += 1
                if r.chunk_id not in seen_ids:
                    seen_ids.add(r.chunk_id)
                    interleaved.append(r)
            
            if len(interleaved) >= top_k:
                break
            
            if s_idx < len(sparse_results):
                r = sparse_results[s_idx]
                s_idx += 1
                if r.chunk_id not in seen_ids:
                    seen_ids.add(r.chunk_id)
                    interleaved.append(r)
        
        return interleaved
    
    def _apply_metadata_filters(
        self,
        results: List[RetrievalResult],
        filters: Dict[str, Any],
    ) -> List[RetrievalResult]:
        """Apply metadata filters to results (post-fusion fallback).
        
        This is a backup filter mechanism for cases where the underlying
        storage doesn't fully support the filter syntax.
        
        Args:
            results: Results to filter.
            filters: Filter conditions to apply.
            
        Returns:
            Filtered results.
        """
        if not filters:
            return results
        
        filtered = []
        for result in results:
            if self._matches_filters(result.metadata, filters):
                filtered.append(result)
        
        return filtered
    
    def _matches_filters(
        self,
        metadata: Dict[str, Any],
        filters: Dict[str, Any],
    ) -> bool:
        """Check if metadata matches all filter conditions.
        
        Args:
            metadata: Result metadata.
            filters: Filter conditions.
            
        Returns:
            True if all filters match, False otherwise.
        """
        for key, value in filters.items():
            if key == "collection":
                # Collection might be in different metadata keys
                meta_collection = (
                    metadata.get("collection") 
                    or metadata.get("source_collection")
                )
                if meta_collection != value:
                    return False
            elif key == "doc_type":
                if metadata.get("doc_type") != value:
                    return False
            elif key == "tags":
                # Tags is a list - check intersection
                meta_tags = metadata.get("tags", [])
                if not isinstance(value, list):
                    value = [value]
                if not set(meta_tags) & set(value):
                    return False
            elif key == "source_path":
                # Partial match for path
                source = metadata.get("source_path", "")
                if value not in source:
                    return False
            else:
                # Generic exact match
                if metadata.get(key) != value:
                    return False
        
        return True


def create_hybrid_search(
    settings: Optional[Settings] = None,
    query_processor: Optional[QueryProcessor] = None,
    dense_retriever: Optional[DenseRetriever] = None,
    sparse_retriever: Optional[SparseRetriever] = None,
    vision_retriever: Optional[VisionRetriever] = None,
    fusion: Optional[RRFFusion] = None,
    collection: Optional[str] = None,
) -> HybridSearch:
    """Factory function to create HybridSearch with default components.
    
    This is a convenience function that creates a HybridSearch with
    default RRFFusion if not provided.
    
    Args:
        settings: Application settings.
        query_processor: QueryProcessor instance.
        dense_retriever: DenseRetriever instance.
        sparse_retriever: SparseRetriever instance.
        fusion: RRFFusion instance. If None, creates default with k=60.
        
    Returns:
        Configured HybridSearch instance.
    
    Example:
        >>> hybrid = create_hybrid_search(
        ...     settings=settings,
        ...     query_processor=QueryProcessor(),
        ...     dense_retriever=dense_retriever,
        ...     sparse_retriever=sparse_retriever,
        ... )
    """
    # Create default fusion if not provided
    if fusion is None:
        from src.core.query_engine.fusion import RRFFusion
        rrf_k = 60
        if settings is not None:
            retrieval_config = getattr(settings, 'retrieval', None)
            if retrieval_config is not None:
                rrf_k = getattr(retrieval_config, 'rrf_k', 60)
        fusion = RRFFusion(k=rrf_k)

    if (
        vision_retriever is None
        and settings is not None
        and bool(getattr(getattr(settings, "vision_embedding", None), "enabled", False))
    ):
        from src.core.query_engine.vision_retriever import VisionRetriever

        target_collection = collection or str(
            getattr(getattr(settings, "vector_store", None), "collection_name", "default")
        )
        vision_retriever = VisionRetriever.from_settings(
            settings,
            collection=target_collection,
        )
    
    return HybridSearch(
        settings=settings,
        query_processor=query_processor,
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        vision_retriever=vision_retriever,
        fusion=fusion,
    )
