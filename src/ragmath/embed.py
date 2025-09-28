from typing import List, Dict, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
from .config import EmbedConfig


_NAME_MAP = {
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-m3": "BAAI/bge-m3",
}


class Embedder:
    def __init__(self, cfg: EmbedConfig):
        name = _NAME_MAP.get(cfg.model_name, cfg.model_name)
        self.model = SentenceTransformer(name, device=cfg.device)
        self.normalize = cfg.normalize
        self.batch_size = cfg.batch_size

    def encode(self, texts: List[str]) -> np.ndarray:
        emb = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)
