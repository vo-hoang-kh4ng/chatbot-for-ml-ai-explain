# In src/ragmath/generator.py
from typing import List
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

PEDAGOGY_PROMPT = (
    "You are a careful math tutor for AI/ML students. Use the retrieved context to explain clearly.\n\n"
    "Guidelines:\n"
    "1. Respond in the same language as the question.\n"
    "2. If the context contains relevant information, explain step by step with examples.\n"
    "3. If the context is insufficient, say what information is missing.\n"
    "4. Be precise with mathematical concepts and formulas.\n\n"
    "Question: {question}\n\n"
    "Context:\n{context}\n\n"
    "Answer:"
)

class Generator:
    def __init__(self, model_name: str = "google/flan-t5-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.eval()

    def generate(self, question: str, contexts: List[str], max_new_tokens: int = 384, temperature: float = 0.0, top_p: float = 0.95) -> str:
        context = "\n---\n".join(contexts)
        prompt = PEDAGOGY_PROMPT.format(question=question, context=context)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            if temperature <= 0.0:
                # Deterministic mode
                outputs = self.model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                )
            else:
                # Sampling mode
                outputs = self.model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                )
        
        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        if not text:
            return (
                "Xin lỗi, mình chưa tạo được câu trả lời từ ngữ cảnh hiện có. "
                "Có thể ngữ cảnh truy hồi chưa đủ. Hãy thử hỏi lại cụ thể hơn hoặc tăng top-k."
            )
        return text