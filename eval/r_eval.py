import json
from pathlib import Path
from typing import List, Dict
import numpy as np
from ragmath.embed import Embedder
from ragmath.vectorstore_faiss import FAISSStore
from ragmath.retriever import retrieve
from ragmath.config import EmbedConfig


def precision_at_k(rel_indices: List[int], retrieved_indices: List[int], k: int) -> float:
    rel_set = set(rel_indices)
    return sum(1 for idx in retrieved_indices[:k] if idx in rel_set) / max(1, k)


def mrr(rel_indices: List[int], retrieved_indices: List[int]) -> float:
    rel_set = set(rel_indices)
    for rank, idx in enumerate(retrieved_indices, 1):
        if idx in rel_set:
            return 1.0 / rank
    return 0.0


def run_r_eval(index_dir: Path, queries_path: Path, embed_model: str = "all-MiniLM-L6-v2", k: int = 3):
    # queries_path: JSONL with {"query": str, "relevant": [chunk_indices]}
    store = FAISSStore.load(index_dir)
    emb = Embedder(EmbedConfig(model_name=embed_model))

    P_at_k, MRR = [], []

    with queries_path.open() as f:
        for line in f:
            ex = json.loads(line)
            q = ex["query"]
            rel = ex.get("relevant", [])
            q_emb = emb.encode([q])
            hits = store.search(q_emb, k=k)
            retrieved = [i for i, _ in hits if i >= 0]
            P_at_k.append(precision_at_k(rel, retrieved, k))
            MRR.append(mrr(rel, retrieved))

    print({
        "P@K": float(np.mean(P_at_k) if P_at_k else 0.0),
        "MRR": float(np.mean(MRR) if MRR else 0.0),
        "K": k,
        "N": len(P_at_k),
    })


if __name__ == "__main__":
    import click
    @click.command()
    @click.option("--index", "index_dir", type=click.Path(exists=True, file_okay=False), required=True)
    @click.option("--queries", type=click.Path(exists=True), required=True)
    @click.option("--model", default="all-MiniLM-L6-v2")
    @click.option("--k", default=3, type=int)
    def main(index_dir, queries, model, k):
        run_r_eval(Path(index_dir), Path(queries), model, k)
    main()
