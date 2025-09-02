from pydantic import BaseModel
from dataclasses import dataclass

@dataclass
class Defaults:
    chunk_size: int = 800
    chunk_overlap: int = 120
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 4
    max_new_tokens: int = 256
    temperature: float = 0.6

class GenAIConfig(BaseModel):
    model_dir: str
    max_new_tokens: int = Defaults.max_new_tokens
    temperature: float = Defaults.temperature
    top_k: int = 50
    top_p: float = 0.9
