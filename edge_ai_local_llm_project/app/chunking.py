import os
from typing import List, Tuple
from pypdf import PdfReader

def _read_pdf(path: str) -> str:
    try:
        reader = PdfReader(path)
        texts = []
        for page in reader.pages:
            txt = page.extract_text() or ""
            texts.append(txt)
        return "\n".join(texts)
    except Exception as e:
        print(f"[WARN] PDF read failed {path}: {e}")
        return ""

def read_text_files(data_dir: str, exts=('.txt', '.md', '.pdf')) -> List[Tuple[str, str]]:
    docs = []
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(exts):
                path = os.path.join(root, f)
                try:
                    if f.lower().endswith(".pdf"):
                        txt = _read_pdf(path)
                    else:
                        with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
                            txt = fh.read()
                    if txt and txt.strip():
                        docs.append((path, txt))
                except Exception as e:
                    print(f"[WARN] Skipping {path}: {e}")
    return docs

def split_text(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> List[str]:
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        chunk = text[i:i+chunk_size]
        chunks.append(chunk)
        i += max(1, chunk_size - chunk_overlap)
    return chunks
