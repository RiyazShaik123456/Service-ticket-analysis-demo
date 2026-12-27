"""Train a small spaCy NER model for equipment names and error codes."""
import random

import spacy
from spacy.training import Example


def annotate(ticket):
    spans = []
    for key, label in (("equipment", "EQUIPMENT"), ("code", "ERROR_CODE")):
        start = ticket["text"].index(ticket[key])
        spans.append((start, start + len(ticket[key]), label))
    return ticket["text"], {"entities": spans}


def train(tickets, epochs: int = 8, seed: int = 42):
    spacy.util.fix_random_seed(seed)
    nlp = spacy.blank("en")
    ner = nlp.add_pipe("ner")
    for label in ("EQUIPMENT", "ERROR_CODE"):
        ner.add_label(label)
    data = [annotate(t) for t in tickets]
    examples = [Example.from_dict(nlp.make_doc(text), ann) for text, ann in data]
    optimizer = nlp.initialize(lambda: examples)
    rng = random.Random(seed)
    for _ in range(epochs):
        rng.shuffle(examples)
        for batch in spacy.util.minibatch(examples, size=32):
            nlp.update(batch, sgd=optimizer)
    return nlp


def evaluate(nlp, tickets) -> dict:
    examples = [Example.from_dict(nlp.make_doc(text), ann) for text, ann in map(annotate, tickets)]
    scores = nlp.evaluate(examples)
    return {"precision": scores["ents_p"], "recall": scores["ents_r"], "f1": scores["ents_f"]}
