
from typing import Optional
import onnxruntime_genai as og

class OnnxGenAILLM:
    def __init__(self, model_dir: str, max_new_tokens: int = 256, temperature: float = 0.6, top_k: int = 50, top_p: float = 0.9):
        self.model = og.Model(model_dir)
        self.tokenizer = og.Tokenizer(self.model)
        self.params = og.GeneratorParams(self.model)
        self.params.set_search_options(max_length=max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p)

    def generate(self, prompt: str, stop: Optional[list[str]] = None) -> str:
        input_ids = self.tokenizer.encode(prompt)
        self.params.set_input_ids(input_ids)
        generator = og.Generator(self.model, self.params)

        
        while not generator.is_done():
            generator.compute_logits()
            generator.generate_next_token()

     
        seq = generator.get_sequence(0)
        text = self.tokenizer.decode(seq)
        if stop:
            for s in stop:
                if s in text:
                    text = text.split(s)[0]
        return text
