"""Small web app for the demo: entity extraction and failure prediction (no BERT/RoBERTa)."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

import score

app = FastAPI(title="Service Ticket Analysis (demo, synthetic data)")
score.init(str(Path(__file__).parent / "outputs"))


class Ticket(BaseModel):
    text: str = Field(min_length=3, max_length=1000, examples=["pump P-101 reported oil leak with code E-204"])
    repeat_count: int = Field(ge=0, le=100, examples=[3])
    days_since_service: int = Field(ge=0, le=3650, examples=[200])


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.post("/analyze")
def analyze(ticket: Ticket):
    return score.run(ticket.model_dump_json())
