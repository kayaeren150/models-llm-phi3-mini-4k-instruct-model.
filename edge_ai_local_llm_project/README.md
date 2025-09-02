
> **NOTE / ÖNEMLİ NOT**
> This repository contains the **framework only** (RAG pipeline, embeddings, ONNX GenAI wrapper, CLI).
> **Model weights are NOT included.** You must download/provide an ONNX GenAI model under `models/llm/<model_name>/`
> (e.g., `models/llm/phi3-mini-4k-instruct/` with `model.onnx`, `tokenizer.json`, `config.json`, etc.).
>
> Bu depo **yalnızca iskelet/framework** içerir. **Model dosyaları (ağırlıklar) dahil değildir.**
> ONNX GenAI formatındaki modeli `models/llm/<model_adi>/` altına kendiniz koymalısınız.


# Edge AI – Local LLM Assistant (ONNX GenAI + RAG)

This project implements a **local, on-device LLM assistant** with **Retrieval-Augmented Generation (RAG)**:
- **ONNX Runtime GenAI** for LLM inference (e.g., Phi-3 / Llama / Mistral in ONNX).
- **Sentence-Transformers** embeddings for **semantic search** over your local documents.
- **No cloud dependency**: everything runs on your Apple Silicon (M1/M2/M3).

> Target LOC (Edge MVP+): ~350–600 lines total across modules.

## Features
- 🔒 100% local inference (privacy-first)
- ⚡ Real-time responses on Apple Silicon
- 🔎 Semantic search (RAG) over your files
- 🧱 Simple CLI: `index` your docs → `ask` your question

---

## 1) Setup

### 1.1. Python env
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Tip (macOS ARM):** If `onnxruntime-genai` fails to install from wheel, try:
> ```bash
> pip install --pre onnxruntime-genai
> ```
> Or follow the official build instructions from Microsoft.

### 1.2. Models
- **LLM (ONNX GenAI format):** put your model folder under `models/llm` (e.g., `models/llm/phi3-mini-4k-instruct`).
- **Embeddings:** default is `sentence-transformers/all-MiniLM-L6-v2` (downloaded automatically by `sentence_transformers`).

Tree example:
```
edge_ai_local_llm_project/
  app/
  models/
    llm/
      phi3-mini-4k-instruct/
        config.json
        model.onnx
        tokenizer.json
        ...
  data/
    docs/
      doc1.txt
      doc2.md
```

---

## 2) Usage

### 2.1. Index your local docs
```bash
python -m app.cli index --data-dir ./data/docs --index-path ./index_store
```

- Reads `.txt`/`.md` files
- Splits into chunks (configurable)
- Creates `index_store` (embeddings + metadata)

### 2.2. Ask questions (RAG)
```bash
python -m app.cli ask --index-path ./index_store --model-dir ./models/llm/phi3-mini-4k-instruct --question "Summarize the docs about X"
```

Optional params:
- `--top-k 4`  (retrieval count)
- `--max-new-tokens 256`
- `--temperature 0.6`

---

## 3) Files

- `app/cli.py` — CLI entrypoints (`index`, `ask`)
- `app/chunking.py` — text loading & chunking
- `app/embeddings.py` — sentence-transformers embeddings
- `app/vectorstore.py` — simple numpy-based vector store (cosine similarity)
- `app/inference_onnx_genai.py` — **ONNX Runtime GenAI** LLM inference
- `app/pipeline.py` — RAG pipeline (retrieve → prompt → generate)
- `app/config.py` — constants & defaults
- `requirements.txt` — dependencies

---

## 4) Notes

- **Core ML path**: If you prefer Core ML, convert your model using `coremltools` or use Apple's `mlx` stack. You can add a new `inference_coreml.py` following the same interface as `OnnxGenAILLM`.
- **FAISS**: For small corpora, numpy cosine similarity is enough. If you want scale, add FAISS.
- **PDFs**: To index PDFs, extend `chunking.py` with a PDF reader (e.g., `pypdf`).

---

## 5) Prompt Template (RAG)

The pipeline constructs:
```
[System]
You are a concise assistant. Use the provided CONTEXT to answer.
If the answer is not in the context, say you don't know.

[Context]
<top-k retrieved chunks>

[User]
<question>
```
