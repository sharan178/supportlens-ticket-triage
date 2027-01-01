from functools import lru_cache
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator
from .model import TriageModel

app = FastAPI(title="SupportLens", version="0.1.0",
              description="Explainable routing and priority recommendations. Synthetic data; human review required.")

@lru_cache(maxsize=1)
def get_model():
    return TriageModel.train()

class TicketInput(BaseModel):
    text: str = Field(min_length=8, max_length=3000)

    @field_validator("text")
    @classmethod
    def validate_text(cls, text):
        text = text.strip()
        if len(text) < 8:
            raise ValueError("Please provide at least eight non-whitespace characters.")
        return text

@app.get("/", response_class=HTMLResponse)
def home():
    return Path(__file__).with_name("index.html").read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/metrics")
def metrics():
    return get_model().metrics

@app.post("/predict")
def predict(ticket: TicketInput):
    return get_model().predict(ticket.text)
