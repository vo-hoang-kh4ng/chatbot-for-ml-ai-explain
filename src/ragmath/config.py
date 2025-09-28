from pydantic import BaseModel
from typing import Optional


class EmbedConfig(BaseModel):
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    normalize: bool = True
    batch_size: int = 32
    device: Optional[str] = None  # "cpu", "cuda", or auto


class ChunkConfig(BaseModel):
    target_tokens: int = 256
    overlap_tokens: int = 64
    use_headings_split: bool = True


class FAISSConfig(BaseModel):
    metric: str = "ip"  # or "l2"
    nprobe: int = 10


class GenerateConfig(BaseModel):
    model_name: str = "google/flan-t5-base"
    max_new_tokens: int = 384
    temperature: float = 0.1
    top_p: float = 0.95


class RAGConfig(BaseModel):
    embed: EmbedConfig = EmbedConfig()
    chunk: ChunkConfig = ChunkConfig()
    faiss: FAISSConfig = FAISSConfig()
    generate: GenerateConfig = GenerateConfig()
    top_k: int = 3
