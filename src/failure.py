"""XGBoost failure prediction from ticket text signals and service history."""
import re

from sklearn.metrics import precision_recall_fscore_support
from xgboost import XGBClassifier

KEYWORDS = ["vibration", "noise", "leak", "trip", "fault", "burnt", "freeze", "timeout", "error"]
FEATURES = KEYWORDS + ["repeat_count", "days_since_service"]


def features(ticket) -> list[float]:
    words = set(re.findall(r"[a-z]+", ticket["text"].lower()))
    return [float(k in words) for k in KEYWORDS] + [ticket["repeat_count"], ticket["days_since_service"]]


def train(tickets):
    model = XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.08, random_state=42)
    model.fit([features(t) for t in tickets], [t["failed"] for t in tickets])
    return model


def evaluate(model, tickets) -> dict:
    predicted = model.predict([features(t) for t in tickets])
    p, r, f1, _ = precision_recall_fscore_support(
        [t["failed"] for t in tickets], predicted, average="binary", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f1)}
