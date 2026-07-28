"""Joint text-image embedding contracts and providers."""

from src.libs.embedding.multimodal.base_vision_embedding import (
    BaseVisionEmbedding,
    VisionEmbeddingResult,
)
from src.libs.embedding.multimodal.base_page_embedding import (
    BasePageEmbedding,
    PageEmbeddingResult,
)
from src.libs.embedding.multimodal.page_embedding_factory import PageEmbeddingFactory
from src.libs.embedding.multimodal.dashscope_vision_embedding import (
    DashScopeVisionEmbedding,
    VisionEmbeddingError,
)
from src.libs.embedding.multimodal.local_vision_embedding import (
    LocalVisionEmbedding,
)
from src.libs.embedding.multimodal.vision_embedding_factory import (
    VisionEmbeddingFactory,
)

__all__ = [
    "BaseVisionEmbedding",
    "DashScopeVisionEmbedding",
    "LocalVisionEmbedding",
    "VisionEmbeddingError",
    "VisionEmbeddingFactory",
    "VisionEmbeddingResult",
    "BasePageEmbedding",
    "PageEmbeddingResult",
    "PageEmbeddingFactory",
]
