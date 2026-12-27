"""Azure ML online endpoint entry point."""
import json
import os

import spacy
from xgboost import XGBClassifier

from src.failure import features

nlp = model = None


def init(model_dir: str | None = None):
    global nlp, model
    root = model_dir or os.path.join(os.environ["AZUREML_MODEL_DIR"], "outputs")
    nlp = spacy.load(f"{root}/ner")
    model = XGBClassifier()
    model.load_model(f"{root}/failure.json")


def run(raw: str) -> dict:
    ticket = json.loads(raw)
    return {
        "entities": [{"text": e.text, "label": e.label_} for e in nlp(ticket["text"]).ents],
        "failure_probability": float(model.predict_proba([features(ticket)])[0][1]),
    }
