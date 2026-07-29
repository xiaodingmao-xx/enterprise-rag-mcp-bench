"""Pure response formatting helpers shared by MCP retrieval tools."""

from __future__ import annotations

import base64
import binascii
from typing import Any

from src.core.response.response_builder import MCPToolResponse


def use_english(query: str, language: str) -> bool:
    if language == "en":
        return True
    if language == "zh":
        return False
    return all(ord(char) < 128 for char in query)


def format_answer_content(payload: dict[str, Any]) -> str:
    lines = ["## Answer", "", payload.get("answer", "")]
    citations = payload.get("citations") or []
    if citations:
        lines.extend(["", "## Citations"])
        for citation in citations:
            page = citation.get("page")
            page_text = "" if page is None else f", page={page}"
            lines.append(
                f"[{citation['citation_id']}] source={citation['source']}"
                f"{page_text}, chunk_id={citation['chunk_id']}"
            )
    if payload.get("warnings"):
        lines.extend(["", "## Warnings"])
        lines.extend(f"- {warning}" for warning in payload["warnings"])
    return "\n".join(lines)


def no_results_answer(query: str, language: str) -> str:
    if use_english(query, language):
        return (
            "I could not retrieve enough relevant information from the knowledge base, "
            "so I cannot answer this question based on the current corpus."
        )
    return "未在知识库中检索到足够相关的信息，因此无法基于当前知识库回答该问题。"


def insufficient_answer(
    contexts: list[Any],
    query: str,
    language: str,
) -> str:
    if use_english(query, language):
        prefix = (
            "The current knowledge base does not contain enough strong evidence. "
            "The following is only a brief summary of possibly relevant context:"
        )
    else:
        prefix = "当前知识库中的相关信息不足，以下仅是可能相关内容的简要概括："
    return context_summary(prefix, contexts)


def answer_generation_disabled_answer(
    contexts: list[Any],
    query: str,
    language: str,
) -> str:
    prefix = (
        "Answer generation is disabled; returning grounded context summary:"
        if use_english(query, language)
        else "服务端答案生成已关闭，返回基于检索上下文的概括："
    )
    return context_summary(prefix, contexts)


def answer_generation_failed_answer(
    contexts: list[Any],
    query: str,
    language: str,
) -> str:
    prefix = (
        "The answer generation service is unavailable; returning grounded context summary:"
        if use_english(query, language)
        else "答案生成服务暂不可用，返回基于检索上下文的概括："
    )
    return context_summary(prefix, contexts)


def context_summary(prefix: str, contexts: list[Any]) -> str:
    lines = [prefix]
    for context in contexts[:3]:
        snippet = " ".join((context.text or "").split())[:220]
        lines.append(f"- {snippet} [{context.citation_id}]")
    return "\n".join(lines)


def source_dicts(contexts: list[Any]) -> list[dict[str, Any]]:
    seen = set()
    sources = []
    for context in contexts:
        key = (context.source, context.page, context.chunk_id)
        if key in seen:
            continue
        seen.add(key)
        sources.append(context.to_source_dict())
    return sources


def dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def build_error_response(
    query: str,
    collection: str,
    error_message: str,
) -> MCPToolResponse:
    content = "## 查询失败\n\n"
    content += f"查询: **{query}**\n"
    content += f"集合: `{collection}`\n\n"
    content += f"**错误信息:** {error_message}\n\n"
    content += "请检查:\n"
    content += "- 数据库连接是否正常\n"
    content += "- 集合是否已创建并包含数据\n"
    content += "- 配置文件是否正确\n"

    return MCPToolResponse(
        content=content,
        citations=[],
        metadata={
            "query": query,
            "collection": collection,
            "error": error_message,
        },
        is_empty=True,
    )


def invalid_parameters_message(error: Exception) -> str:
    return f"参数错误: {error}"


def internal_error_message(operation: str) -> str:
    return f"内部错误: {operation}失败"


def split_base64_image(image: str) -> tuple[str, str]:
    """Return the detected image MIME type and encoded payload."""
    if image.startswith("data:"):
        header, separator, encoded = image.partition(",")
        if not separator or ";base64" not in header:
            raise ValueError("image data URI must use Base64 encoding")
        return header[5:].split(";", 1)[0].lower(), encoded
    try:
        raw = base64.b64decode(image, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("image must be an upload path or valid Base64") from exc
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", image
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", image
    if raw.startswith(b"BM"):
        return "image/bmp", image
    raise ValueError("Raw Base64 image must be JPG, PNG, or BMP")
