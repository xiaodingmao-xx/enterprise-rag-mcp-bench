"""
MCP Server Tools.

This package contains the MCP tool definitions exposed to clients.
"""

from src.mcp_server.tools.query_knowledge_hub import (
    TOOL_NAME as QUERY_KNOWLEDGE_HUB_NAME,
    TOOL_DESCRIPTION as QUERY_KNOWLEDGE_HUB_DESCRIPTION,
    TOOL_INPUT_SCHEMA as QUERY_KNOWLEDGE_HUB_SCHEMA,
    QueryKnowledgeHubTool,
    query_knowledge_hub_handler,
    register_tool as register_query_knowledge_hub,
)
from src.mcp_server.tools.search_by_image import (
    TOOL_DESCRIPTION as SEARCH_BY_IMAGE_DESCRIPTION,
    TOOL_INPUT_SCHEMA as SEARCH_BY_IMAGE_SCHEMA,
    TOOL_NAME as SEARCH_BY_IMAGE_NAME,
    SearchByImageTool,
    register_tool as register_search_by_image,
    search_by_image_handler,
)

__all__ = [
    "QUERY_KNOWLEDGE_HUB_NAME",
    "QUERY_KNOWLEDGE_HUB_DESCRIPTION",
    "QUERY_KNOWLEDGE_HUB_SCHEMA",
    "QueryKnowledgeHubTool",
    "query_knowledge_hub_handler",
    "register_query_knowledge_hub",
    "SEARCH_BY_IMAGE_NAME",
    "SEARCH_BY_IMAGE_DESCRIPTION",
    "SEARCH_BY_IMAGE_SCHEMA",
    "SearchByImageTool",
    "search_by_image_handler",
    "register_search_by_image",
]
