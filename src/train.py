"""Train and evaluate the NER and failure models, then save them."""
import json
from pathlib import Path

from src import failure, ner
from src.data import make_tickets


def main(out: str = "outputs"):
    tickets = make_tickets()
    split = int(len(tickets) * 0.8)
    train_set, test_set = tickets[:split], tickets[split:]
    Path(out).mkdir(exist_ok=True)
    nlp = ner.train(train_set)
    model = failure.train(train_set)
    metrics = {"ner": ner.evaluate(nlp, test_set), "failure": failure.evaluate(model, test_set)}
    nlp.to_disk(f"{out}/ner")
    model.save_model(f"{out}/failure.json")
    Path(f"{out}/metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
