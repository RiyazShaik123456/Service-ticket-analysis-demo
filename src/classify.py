"""Fine-tune BERT or RoBERTa to classify tickets.

python -m src.classify --model bert-base-uncased
python -m src.classify --model roberta-base
"""
import argparse

import torch
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import make_tickets

LABELS = ["electrical", "mechanical", "software"]


def run(model_name: str, tickets, epochs: int = 2, batch: int = 16) -> dict:
    torch.manual_seed(42)
    split = int(len(tickets) * 0.8)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(LABELS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)

    def encode(rows):
        enc = tokenizer([r["text"] for r in rows], padding=True, truncation=True, max_length=64, return_tensors="pt")
        enc["labels"] = torch.tensor([LABELS.index(r["category"]) for r in rows])
        return enc

    model.train()
    for _ in range(epochs):
        for i in range(0, split, batch):
            optimizer.zero_grad()
            model(**encode(tickets[i:min(i + batch, split)])).loss.backward()
            optimizer.step()

    model.eval()
    test = tickets[split:]
    with torch.no_grad():
        predicted = model(**encode(test)).logits.argmax(1).tolist()
    p, r, f1, _ = precision_recall_fscore_support(
        [LABELS.index(t["category"]) for t in test], predicted, average="macro", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="bert-base-uncased")
    args = parser.parse_args()
    print(args.model, run(args.model, make_tickets()))
