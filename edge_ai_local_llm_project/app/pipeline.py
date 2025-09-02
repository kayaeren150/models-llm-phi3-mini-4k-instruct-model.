from typing import List, Dict, Any
from .embeddings import Embeddings
from .vectorstore import NumpyVectorStore
from .chunking import read_text_files, split_text
from .inference_onnx_genai import OnnxGenAILLM
from .config import Defaults, GenAIConfig
import numpy as np
import os

SYSTEM_PROMPT = """You are a concise AI assistant.
Use the provided CONTEXT to answer the USER question.
If the answer is not in the context, say you don't know.
Answer in the same language as the question.
"""

def build_index(data_dir: str, index_path: str, chunk_size: int = Defaults.chunk_size, chunk_overlap: int = Defaults.chunk_overlap, embedding_model: str = Defaults.embedding_model):
    docs = read_text_files(data_dir)
    chunks: List[str] = []
    metas: List[Dict[str, Any]] = []
    for path, text in docs:
        for idx, ch in enumerate(split_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)):
            chunks.append(ch)
            metas.append({"source": path, "chunk_id": idx})

    encoder = Embeddings(embedding_model)
    store = NumpyVectorStore(index_path)
    store.build(chunks, metas, encoder)
    return len(chunks)

def retrieve(index_path: str, query: str, top_k: int = Defaults.top_k, embedding_model: str = Defaults.embedding_model):
    encoder = Embeddings(embedding_model)
    store = NumpyVectorStore(index_path)
    qvec = encoder.encode([query])[0]
    results = store.search(qvec, top_k=top_k)  
    return results

def make_prompt(question: str, retrieved: List[tuple]) -> str:
    ctx_parts = []
    for score, meta, text in retrieved:
        src = meta.get('source', 'unknown')
        cid = meta.get('chunk_id', 0)
        ctx_parts.append(f"[Source: {src} | chunk {cid} | score {score:.3f}]\n{text}")
    ctx = "\n\n".join(ctx_parts)
    prompt = f"""[SYSTEM]
{SYSTEM_PROMPT}

[CONTEXT]
{ctx}

[USER]
{question}

[ASSISTANT]
"""
    return prompt

def answer_with_rag(question: str, model_dir: str, index_path: str, top_k: int = Defaults.top_k, max_new_tokens: int = Defaults.max_new_tokens, temperature: float = Defaults.temperature, embedding_model: str = Defaults.embedding_model) -> str:
    results = retrieve(index_path, question, top_k=top_k, embedding_model=embedding_model)
    prompt = make_prompt(question, results)
    llm = OnnxGenAILLM(model_dir, max_new_tokens=max_new_tokens, temperature=temperature)
    out = llm.generate(prompt, stop=["\n[SYSTEM]", "\n[USER]", "\n[CONTEXT]"])
    return out
