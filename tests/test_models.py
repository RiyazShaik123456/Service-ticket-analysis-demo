import json

import score
from src import failure, ner
from src.data import make_tickets
from src.train import main


def test_data_is_repeatable():
    assert make_tickets(5) == make_tickets(5)


def test_features_length():
    assert len(failure.features(make_tickets(1)[0])) == len(failure.FEATURES)


def test_train_save_and_score(tmp_path):
    main(str(tmp_path))
    score.init(str(tmp_path))
    result = score.run(json.dumps(make_tickets(1, seed=7)[0]))
    assert 0 <= result["failure_probability"] <= 1
    assert {e["label"] for e in result["entities"]} <= {"EQUIPMENT", "ERROR_CODE"}
