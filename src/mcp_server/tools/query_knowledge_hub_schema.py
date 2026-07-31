"""Public schema and configuration for the knowledge-hub MCP tool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

TOOL_NAME = "query_knowledge_hub"
TOOL_DESCRIPTION = """Search the knowledge base for relevant documents.

This tool uses hybrid search (semantic + keyword) to find the most relevant
documents matching your query. Results include source citations for reference.

Parameters:
- query: Your search question or keywords
- top_k: Maximum number of results (default: 5)
- collection: Limit search to a specific document collection
"""

TOOL_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "The search query or question to find relevant documents for.",
        },
        "top_k": {
            "type": "integer",
            "description": "Maximum number of results to return.",
            "default": 5,
            "minimum": 1,
            "maximum": 20,
        },
        "collection": {
            "type": "string",
            "description": "Optional collection name to limit the search scope.",
        },
        "mode": {
            "type": "string",
            "enum": ["contexts", "answer", "page"],
            "description": (
                "Return text contexts, generate a grounded answer, or retrieve "
                "complete PDF page screenshots."
            ),
            "default": "contexts",
        },
        "answer_style": {
            "type": "string",
            "enum": ["concise", "detailed", "bullet"],
            "description": "Answer style used when mode='answer'.",
            "default": "concise",
        },
        "language": {
            "type": "string",
            "enum": ["auto", "zh", "en"],
            "description": "Answer language used when mode='answer'.",
            "default": "auto",
        },
        "include_sources": {
            "type": "boolean",
            "description": "Whether to include source metadata in the structured response.",
            "default": True,
        },
        "include_citations": {
            "type": "boolean",
            "description": "Whether to include citation metadata in the structured response.",
            "default": True,
        },
    },
    "required": ["query"],
}


@dataclass
class QueryKnowledgeHubConfig:
    """Runtime defaults for the knowledge-hub MCP tool."""

    default_top_k: int = 5
    max_top_k: int = 20
    default_collection: str = "default"
    enable_rerank: bool = True


SEARCH_BY_IMAGE_NAME = "search_by_image"
SEARCH_BY_IMAGE_DESCRIPTION = (
    "Search a collection using an image from the restricted upload directory "
    "or a Base64-encoded JPG, PNG, or BMP."
)
SEARCH_BY_IMAGE_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "image": {"type": "string"},
        "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
        "collection": {"type": "string"},
        "mode": {
            "type": "string",
            "enum": ["images", "text", "multimodal"],
            "default": "multimodal",
        },
    },
    "required": ["image"],
}
