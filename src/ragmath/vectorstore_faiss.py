from typing import List, Dict, Tuple, Optional
import faiss
import numpy as np
import orjson
from pathlib import Path


class FAISSStore:
    def __init__(self, dim: int, metric: str = "ip"):
        if metric == "ip":
            self.index = faiss.IndexFlatIP(dim)
        elif metric == "l2":
            self.index = faiss.IndexFlatL2(dim)
        else:
            raise ValueError("metric must be 'ip' or 'l2'")
        self.meta: List[Dict] = []
        self.dim = dim
        self.metric = metric

    def add(self, vectors: np.ndarray, metadatas: List[Dict]):
        assert vectors.shape[1] == self.dim
        self.index.add(vectors)
        self.meta.extend(metadatas)

    def search(self, query: np.ndarray, k: int = 3) -> List[Tuple[int, float]]:
        D, I = self.index.search(query.astype(np.float32), k)
        return list(zip(I[0].tolist(), D[0].tolist()))

    def save(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out_dir / "index.faiss"))
        (out_dir / "meta.json").write_bytes(orjson.dumps(self.meta))
        (out_dir / "config.json").write_bytes(orjson.dumps({"dim": self.dim, "metric": self.metric}))

    @staticmethod
    def load(in_dir: Path) -> "FAISSStore":
        config = orjson.loads((in_dir / "config.json").read_bytes())
        store = FAISSStore(dim=config["dim"], metric=config["metric"])
        store.index = faiss.read_index(str(in_dir / "index.faiss"))
        store.meta = orjson.loads((in_dir / "meta.json").read_bytes())
        return store
