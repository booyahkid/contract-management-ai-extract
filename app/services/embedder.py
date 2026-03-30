from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np
from ..config import settings

class EmbedderService:
    def __init__(self):
        self.model = SentenceTransformer(settings.embedding_model)
    
    async def embed_text(self, text: str) -> List[float]:
        """Generate embedding for text"""
        try:
            embedding = self.model.encode(text)
            return embedding.tolist()
        except Exception as e:
            raise Exception(f"Failed to generate embedding: {str(e)}")
    
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        try:
            embeddings = self.model.encode(texts)
            return embeddings.tolist()
        except Exception as e:
            raise Exception(f"Failed to generate batch embeddings: {str(e)}")
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        return settings.embedding_dimension
    
    async def health_check(self) -> str:
        """Check if embedder is working"""
        try:
            test_embedding = await self.embed_text("test")
            return f"available (dim: {len(test_embedding)})"
        except Exception:
            return "unavailable"
