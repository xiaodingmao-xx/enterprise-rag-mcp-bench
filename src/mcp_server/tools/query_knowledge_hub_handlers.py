"""Focused response handlers for the knowledge-hub MCP tool."""

from __future__ import annotations

import logging
from typing import Any

from src.core.response.citation import CitationRecord
from src.core.response.multimodal_assembler import MultimodalAssembler
from src.core.response.response_builder import MCPToolResponse, ResponseBuilder
from src.core.response.retrieval_status import (
    RetrievalStatus,
    assess_retrieval_status,
    contexts_from_results,
)
from src.core.types import RetrievalResult
from src.security.context import RequestContext

logger = logging.getLogger(__name__)


def select_initializer(tool: Any, mode: str) -> Any:
    return tool._ensure_page_initialized if mode == "page" else tool._ensure_initialized


def retrieve_page_results(
    tool: Any,
    query: str,
    top_k: int,
    request_context: RequestContext,
) -> list[RetrievalResult]:
    return tool._page_retriever.retrieve(
        query,
        top_k=top_k,
        request_context=request_context,
    )


def build_image_search_response(
    tool: Any,
    *,
    text_results: list[RetrievalResult],
    image_results: list[RetrievalResult],
    vision_result_count: int,
    collection: str,
    mode: str,
) -> MCPToolResponse:
    for result in image_results:
        image_id = str(result.metadata.get("image_id") or result.chunk_id)
        result.metadata["images"] = [{"id": image_id, "page": result.metadata.get("page_number")}]
    response = ResponseBuilder(
        multimodal_assembler=MultimodalAssembler(
            image_storage=tool._get_image_storage(),
        )
    ).build(
        [*text_results, *image_results],
        query="[image query]",
        collection=collection,
        include_images=mode in {"images", "multimodal"},
    )
    response.metadata.update(
        {
            "query_modality": "image",
            "mode": mode,
            "vision_result_count": vision_result_count,
            "text_result_count": len(text_results),
        }
    )
    return response


def build_contexts_response(
    tool: Any,
    *,
    results: list[RetrievalResult],
    query: str,
    collection: str,
    include_sources: bool,
    include_citations: bool,
    trace: Any | None,
    response_mode: str = "contexts",
) -> MCPToolResponse:
    answer_settings = tool._answer_generation_settings()
    status = assess_retrieval_status(
        results,
        min_contexts=getattr(answer_settings, "min_contexts", 1),
        min_score=getattr(answer_settings, "min_score", 0.2),
    )
    contexts = contexts_from_results(results)
    response = tool._response_builder.build(
        results=results,
        query=query,
        collection=collection,
    )
    if not include_citations:
        response.citations = []

    response.metadata.update(
        {
            "mode": response_mode,
            "query": query,
            "collection": collection,
            "retrieval_status": status.value,
            "trace_id": getattr(trace, "trace_id", None),
            "results": [
                context.to_result_dict(index, include_citation=include_citations)
                for index, context in enumerate(contexts, start=1)
            ],
            "sources": tool._source_dicts(contexts) if include_sources else [],
        }
    )
    from src.core.response.video_segment_assembler import VideoSegmentAssembler

    video_segments = VideoSegmentAssembler().assemble(results)
    if video_segments:
        response.metadata["video_segments"] = [
            {
                "video_source": segment.video_source,
                "start_ms": segment.start_ms,
                "end_ms": segment.end_ms,
                "evidence_ids": [item.chunk_id for item in segment.evidence],
                "representative_image": segment.representative_image,
            }
            for segment in video_segments
        ]

    tool._record_mode_trace(
        trace,
        mode=response_mode,
        retrieval_status=status.value,
        returned_context_count=len(contexts),
    )
    return response


def build_answer_response(
    tool: Any,
    query: str,
    results: list[RetrievalResult],
    collection: str,
    answer_style: str,
    language: str,
    include_sources: bool,
    include_citations: bool,
    trace: Any | None,
    request_context: RequestContext | None = None,
) -> MCPToolResponse:
    answer_settings = tool._answer_generation_settings()
    status = assess_retrieval_status(
        results,
        min_contexts=getattr(answer_settings, "min_contexts", 1),
        min_score=getattr(answer_settings, "min_score", 0.2),
    )
    contexts = contexts_from_results(
        results,
        max_context_chars=getattr(answer_settings, "max_context_chars", 8000),
    )

    warnings: list[str] = []
    rerank_metadata = (
        dict(getattr(trace, "metadata", {}).get("rerank_metadata", {}) or {}) if trace else {}
    )
    if rerank_metadata.get("used_fallback"):
        warnings.append("RERANK_FALLBACK_USED")
    if rerank_metadata.get("error_code"):
        warnings.append(str(rerank_metadata["error_code"]))
    fallback_reason: str | None = None
    llm_latency_ms = 0.0
    retryable = False
    refused = False
    refusal_reason: str | None = None

    safety_settings = getattr(getattr(tool.settings, "response", None), "safety", None)
    safety_enabled = bool(getattr(safety_settings, "prompt_injection_detection", True))
    safety_before = (
        tool._get_prompt_injection_detector().check(query=query, contexts=contexts)
        if safety_enabled
        else None
    )
    if safety_before is not None:
        warnings.extend(safety_before.warnings)

    pre_decision = tool._get_refusal_policy().decide(
        query=query,
        results=results,
        retrieval_status=status,
        warnings=warnings,
        prompt_injection=bool(safety_before and safety_before.detected),
    )

    if pre_decision.should_refuse:
        answer = pre_decision.message or tool._no_results_answer(query, language)
        warnings.extend(pre_decision.warnings)
        refused = True
        refusal_reason = pre_decision.reason
        retryable = pre_decision.retryable
        fallback_reason = (pre_decision.reason or "refused").lower()
    elif status == RetrievalStatus.NO_RESULTS:
        answer = tool._no_results_answer(query, language)
        warnings.append("NO_RETRIEVAL_RESULTS")
        fallback_reason = "no_results"
    elif status == RetrievalStatus.INSUFFICIENT:
        answer = tool._insufficient_answer(contexts, query, language)
        warnings.append("INSUFFICIENT_RETRIEVAL_RESULTS")
        fallback_reason = "insufficient_retrieval"
    elif not bool(getattr(answer_settings, "enabled", True)):
        answer = tool._answer_generation_disabled_answer(contexts, query, language)
        warnings.append("ANSWER_GENERATION_DISABLED")
        fallback_reason = "answer_generation_disabled"
    else:
        try:
            generated = tool._get_answer_generator().generate(
                query=query,
                contexts=contexts,
                answer_style=answer_style,
                language=language,
                trace=trace,
            )
            answer = generated.answer
            llm_latency_ms = generated.llm_latency_ms
            warnings.extend(generated.warnings)
            fallback_reason = generated.fallback_reason
        except Exception as exc:
            logger.warning(
                "Answer generation failed, using grounded fallback: error_type=%s",
                type(exc).__name__,
            )
            answer = tool._answer_generation_failed_answer(contexts, query, language)
            warnings.append("ANSWER_GENERATION_FAILED")
            fallback_reason = "answer_generation_failed"
            retryable = True

    if bool(getattr(getattr(answer_settings, "hallucination_guard", None), "enabled", True)):
        guard_result = tool._hallucination_guard.validate(answer, contexts, status)
        answer = guard_result.answer
        warnings.extend(guard_result.warnings)

    safety_after = (
        tool._get_prompt_injection_detector().check(answer=answer) if safety_enabled else None
    )
    if safety_after is not None:
        warnings.extend(safety_after.warnings)

    claim_settings = getattr(getattr(tool.settings, "response", None), "claim_extraction", None)
    claim_extractor = tool._get_claim_extractor()
    claims = (
        claim_extractor.extract(answer) if bool(getattr(claim_settings, "enabled", True)) else []
    )
    citation_records = [CitationRecord.from_context(context) for context in contexts]
    citation_settings = getattr(
        getattr(tool.settings, "response", None),
        "citation_verification",
        None,
    )
    if bool(getattr(citation_settings, "enabled", True)):
        citation_verification = tool._get_citation_verifier().verify(
            answer=answer,
            claims=claims,
            contexts=contexts,
            citations=citation_records,
            request_context=request_context,
        )
    else:
        citation_verification = tool._get_citation_verifier().verify(
            answer=answer,
            claims=[],
            contexts=contexts,
            citations=citation_records,
            request_context=request_context,
        )
    warnings.extend(citation_verification.warnings)

    conflict_settings = getattr(
        getattr(tool.settings, "response", None),
        "source_conflict",
        None,
    )
    conflict_result = (
        tool._get_source_conflict_detector().detect(contexts)
        if bool(getattr(conflict_settings, "enabled", True))
        else type("EmptyConflict", (), {"conflicts": [], "warnings": []})()
    )
    warnings.extend(conflict_result.warnings)
    if conflict_result.conflicts and not pre_decision.should_refuse:
        conflict_notice = (
            "The knowledge-base sources conflict and require human confirmation."
            if tool._use_english(query, language)
            else "知识库来源存在冲突，需要人工确认。"
        )
        if conflict_notice not in answer:
            answer = f"{answer.rstrip()}\n\n{conflict_notice}"

    post_decision = tool._get_refusal_policy().decide(
        query=query,
        results=results,
        retrieval_status=status,
        citation_result=citation_verification,
        warnings=warnings,
        prompt_injection=bool(
            (safety_before and safety_before.detected) or (safety_after and safety_after.detected)
        ),
        permission_denied="UNAUTHORIZED_CITATION_REMOVED" in citation_verification.warnings,
        answer=answer,
    )
    if post_decision.should_refuse:
        answer = post_decision.message or answer
        warnings.extend(post_decision.warnings)
        refused = True
        refusal_reason = post_decision.reason
        retryable = retryable or post_decision.retryable
        fallback_reason = (post_decision.reason or "refused").lower()

    valid_citation_ids = {record.citation_id for record in citation_verification.valid_citations}
    safe_contexts = [context for context in contexts if context.citation_id in valid_citation_ids]
    safe_chunk_ids = {context.chunk_id for context in safe_contexts}
    safe_results = [result for result in results if result.chunk_id in safe_chunk_ids]

    confidence_result = tool._get_confidence_scorer().score(
        answer=answer,
        results=results,
        contexts=safe_contexts,
        retrieval_status=status,
        citation_result=citation_verification,
        source_conflicts=conflict_result.conflicts,
        refused=refused,
    )

    warnings = tool._dedupe(warnings)
    grounded = tool._grounded_answer_builder.build(
        query=query,
        generated_answer=answer,
        contexts=safe_contexts,
        retrieval_status=status,
        collection=collection,
        trace_id=getattr(trace, "trace_id", None),
        warnings=warnings,
        include_sources=include_sources,
        include_citations=include_citations,
        citation_records=citation_verification.valid_citations,
        refused=refused,
        refusal_reason=refusal_reason,
        confidence_result=confidence_result,
        citation_verification=citation_verification,
        claims=claims,
        source_conflicts=conflict_result.conflicts,
        rerank_metadata=rerank_metadata,
    )
    payload = grounded.to_dict()
    payload.update(
        {
            "answer_style": answer_style,
            "language": language,
            "llm_latency_ms": round(llm_latency_ms, 2),
            "fallback_reason": fallback_reason,
            "retryable": retryable,
        }
    )

    citations = tool._response_builder.citation_generator.generate(safe_results)
    response = MCPToolResponse(
        content=tool._format_answer_content(payload),
        citations=citations if include_citations else [],
        metadata=payload,
        is_empty=status == RetrievalStatus.NO_RESULTS,
    )

    tool._record_mode_trace(
        trace,
        mode="answer",
        retrieval_status=status.value,
        used_chunk_ids=payload["used_chunk_ids"],
        answer_length=len(answer),
        citation_count=len(payload["citations"]),
        hallucination_warnings=warnings,
        refused=refused,
        refusal_reason=refusal_reason,
        confidence=confidence_result.label,
        confidence_score=confidence_result.score,
        confidence_factors=confidence_result.factors,
        citation_verification=citation_verification.to_dict(),
        unsupported_claim_count=citation_verification.unsupported_claim_count,
        citation_coverage=citation_verification.citation_coverage,
        invalid_citations=citation_verification.invalid_citations,
        llm_latency_ms=round(llm_latency_ms, 2),
        fallback_reason=fallback_reason,
    )
    return response
