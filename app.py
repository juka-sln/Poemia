from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline
import torch

app = FastAPI()

generator = pipeline(
    "text-generation",
    model="LeVraiRon/POMY",
    torch_dtype=torch.float16,   # ~moitié moins de RAM qu'en float32
    low_cpu_mem_usage=True,      # réduit le pic mémoire pendant le chargement
)

class PromptRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 70

@app.post("/generate")
def generate(req: PromptRequest):
    result = generator(
        req.prompt,
        max_new_tokens=req.max_new_tokens,
        do_sample=True,
        temperature=0.75,
        top_p=0.9,
        top_k=50,
        repetition_penalty=1.4,
        no_repeat_ngram_size=3,
        num_return_sequences=1,
    )
    return {"generated_text": result[0]["generated_text"]}

@app.get("/")
def health():
    return {"status": "ok"}
