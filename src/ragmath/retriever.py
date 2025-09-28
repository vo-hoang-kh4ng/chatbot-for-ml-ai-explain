from typing import List, Dict
import numpy as np
from .vectorstore_faiss import FAISSStore


def retrieve(store: FAISSStore, query_emb: np.ndarray, k: int = 3) -> List[Dict]:
    hits = store.search(query_emb, k=k)
    results = []
    for idx, score in hits:
        if idx < 0:
            continue
        meta = store.meta[idx]
        results.append({"score": float(score), **meta})
    return results
