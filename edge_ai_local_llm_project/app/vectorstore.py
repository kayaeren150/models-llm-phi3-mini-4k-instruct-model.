import os, json
from typing import List, Dict, Any, Tuple
import numpy as np

class NumpyVectorStore:
    def __init__(self, index_path: str):
        self.index_path = index_path
        os.makedirs(index_path, exist_ok=True)
        self.vec_path = os.path.join(index_path, 'embeddings.npy')
        self.meta_path = os.path.join(index_path, 'metadata.json')
        self.texts_path = os.path.join(index_path, 'texts.jsonl')

        self.embeddings = None  
        self.metadata = []      
        self.texts = []         

    def _save(self):
        if self.embeddings is not None:
            np.save(self.vec_path, self.embeddings)
        with open(self.meta_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        with open(self.texts_path, 'w', encoding='utf-8') as f:
            for t in self.texts:
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")

    def _load(self):
        if os.path.exists(self.vec_path):
            self.embeddings = np.load(self.vec_path)
        if os.path.exists(self.meta_path):
            with open(self.meta_path, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
        if os.path.exists(self.texts_path):
            self.texts = []
            with open(self.texts_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        self.texts.append(json.loads(line)["text"])
                    except Exception:
                        self.texts.append("")
        if self.embeddings is None:
            self.embeddings = np.zeros((0, 384), dtype='float32')  
        if not self.metadata:
            self.metadata = []
        if not self.texts:
            self.texts = []

    def build(self, texts: List[str], metas: List[Dict[str, Any]], encoder) -> None:
        self._load()
        vecs = encoder.encode(texts)
        if self.embeddings.shape[0] == 0:
            self.embeddings = vecs
            self.metadata = metas
            self.texts = texts
        else:
            self.embeddings = np.vstack([self.embeddings, vecs])
            self.metadata.extend(metas)
            self.texts.extend(texts)
        self._save()

    def search(self, query_vec: np.ndarray, top_k: int = 4) -> List[Tuple[float, Dict[str, Any], str]]:
        self._load()
        if self.embeddings.shape[0] == 0:
            return []
        sims = (self.embeddings @ query_vec.reshape(-1,))
        idxs = np.argsort(-sims)[:top_k]
        results = []
        for i in idxs:
            t = self.texts[i] if i < len(self.texts) else ""
            results.append((float(sims[i]), self.metadata[i], t))
        return results
