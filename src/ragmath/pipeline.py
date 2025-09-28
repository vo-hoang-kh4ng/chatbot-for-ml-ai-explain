# In src/ragmath/pipeline.py
from typing import List, Dict
from pathlib import Path
import numpy as np
from .config import RAGConfig
from .ingest import load_corpus
from .chunk import chunk_text
from .embed import Embedder
from .vectorstore_faiss import FAISSStore
from .retriever import retrieve
from .generator import Generator

class RAGPipeline:
    def __init__(self, cfg: RAGConfig):
        self.cfg = cfg
        self.embedder = Embedder(cfg.embed)
        self.gen = Generator(cfg.generate.model_name)

    def build_index(self, input_dir: Path, index_dir: Path):
        docs = load_corpus(input_dir)
        chunks: List[Dict] = []
        for d in docs:
            cks = chunk_text(
                d["text"],
                target_tokens=self.cfg.chunk.target_tokens,
                overlap_tokens=self.cfg.chunk.overlap_tokens,
                use_headings_split=self.cfg.chunk.use_headings_split,
            )
            for i, c in enumerate(cks):
                chunks.append({
                    "text": c["text"],
                    "source": d["id"],
                    "chunk_id": i,
                })
        texts = [c["text"] for c in chunks]
        emb = self.embedder.encode(texts)
        store = FAISSStore(dim=emb.shape[1], metric=self.cfg.faiss.metric)
        store.add(emb, chunks)
        store.save(index_dir)

    def load_index(self, index_dir: Path) -> FAISSStore:
        return FAISSStore.load(index_dir)

    def answer(self, question: str, index_dir: Path, top_k: int = None) -> Dict:
        top_k = top_k or self.cfg.top_k
        store = self.load_index(index_dir)
        q_emb = self.embedder.encode([question])
        hits = retrieve(store, q_emb, k=top_k)
        
        # Debug: Print retrieved contexts
        print("\n=== DEBUG: Retrieved Contexts ===")
        print(f"Question: {question}")
        print(f"Number of hits: {len(hits)}")
        for i, hit in enumerate(hits, 1):
            print(f"\n--- Context {i} (score={hit['score']:.3f}) ---")
            print(hit['text'][:500] + ("..." if len(hit['text']) > 500 else ""))
        print("="*40 + "\n")
        
        contexts = [h["text"] for h in hits]
        answer = self.gen.generate(
            question,
            contexts,
            max_new_tokens=self.cfg.generate.max_new_tokens,
            temperature=self.cfg.generate.temperature,
            top_p=self.cfg.generate.top_p,
        )
        return {"answer": answer, "contexts": hits}