"""
Embedding utilities for text encoding
"""
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union
from config import settings


class EmbeddingManager:
    """Manages text embeddings using pre-trained models"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.model = SentenceTransformer(self.model_name)
        self.embedding_dim = settings.EMBEDDING_DIMENSION
    
    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Encode text(s) to embeddings
        
        Args:
            texts: Single string or list of strings
            
        Returns:
            numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings
    
    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text"""
        return self.encode(text)[0]
    
    def similarity(self, text1: str, text2: str) -> float:
        """Calculate cosine similarity between two texts"""
        embeddings = self.encode([text1, text2])
        from sklearn.metrics.pairwise import cosine_similarity
        return cosine_similarity(
            embeddings[0].reshape(1, -1),
            embeddings[1].reshape(1, -1)
        )[0][0]


# Global embedding manager instance
embedding_manager = EmbeddingManager()
