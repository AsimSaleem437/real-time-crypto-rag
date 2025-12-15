import os
import pickle
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
EMB_DIM = 384

class VectorStore:
    def __init__(self, dim=EMB_DIM, index_path: str = "faiss_index.bin", meta_path: str = "meta.pkl"):
        self.dim = dim
        self.index_path = index_path
        self.meta_path = meta_path
        self.model = SentenceTransformer(MODEL_NAME)

        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.meta_path, "rb") as f:
                self.meta = pickle.load(f)
        else:
            self.index = faiss.IndexFlatIP(dim)
            self.meta = []

    def _embed(self, texts: List[str]):
        embs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        norms = (embs ** 2).sum(axis=1, keepdims=True) ** 0.5
        embs = embs / (norms + 1e-9)
        return embs

    def add(self, docs: List[Dict[str, Any]]):
        texts = [d["text"] for d in docs]
        embs = self._embed(texts)
        self.index.add(embs)
        for d in docs:
            self.meta.append(d)
        self._persist()

    def search(self, query: str, k: int = 5):
        qemb = self._embed([query])
        D, I = self.index.search(qemb, k)
        results = []
        for idx in I[0]:
            if idx < len(self.meta):
                results.append(self.meta[idx])
        return results

    def _persist(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.meta, f)

if __name__ == "__main__":
    vs = VectorStore()
    docs = [
        {"text": "Bitcoin price rallies on ETF optimism", "source": "news", "ts": "2025-01-01"},
        {"text": "On-chain flows show exchanges net inflows", "source": "glassnode", "ts": "2025-01-02"},
    ]
    vs.add(docs)
    print(vs.search("What are current drivers for bitcoin price?"))
