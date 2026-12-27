"""Synthetic service tickets. Every record is invented."""
import random

EQUIPMENT = ["pump P-101", "motor M-22", "compressor C-7", "conveyor CV-3", "boiler B-2", "fan F-15"]
ISSUES = {
    "mechanical": ["abnormal vibration", "bearing noise", "shaft misalignment", "oil leak"],
    "electrical": ["breaker trip", "insulation fault", "voltage drop", "burnt wiring"],
    "software": ["controller freeze", "sensor reading error", "communication timeout", "screen not responding"],
}
TEMPLATES = [
    "{equipment} reported {issue} with code {code}",
    "Operator found {issue} on {equipment}, error {code}",
    "{code} raised: {equipment} has {issue}",
]


def make_tickets(n: int = 600, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    tickets = []
    for _ in range(n):
        category = rng.choice(list(ISSUES))
        equipment, issue = rng.choice(EQUIPMENT), rng.choice(ISSUES[category])
        code = f"E-{rng.randint(100, 999)}"
        text = rng.choice(TEMPLATES).format(equipment=equipment, issue=issue, code=code)
        repeats, days = rng.randint(0, 5), rng.randint(1, 365)
        risk = 0.35 * repeats + days / 200 + (category == "mechanical") + rng.gauss(0, 0.6)
        tickets.append({"text": text, "category": category, "equipment": equipment, "code": code,
                        "repeat_count": repeats, "days_since_service": days, "failed": int(risk > 2.3)})
    return tickets
