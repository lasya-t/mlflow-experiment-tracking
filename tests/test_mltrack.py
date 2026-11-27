import logging
import warnings

import mlflow
import pytest

from mltrack.data import fingerprint, make_quarter, split
from mltrack.scenario import run

warnings.filterwarnings("ignore")
logging.getLogger("mlflow").setLevel(logging.ERROR)


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    store = tmp_path_factory.mktemp("ml") / "mlflow.db"
    return run(f"sqlite:///{store}")


def test_fingerprint_changes_with_the_data():
    a = make_quarter("2025Q1", n=1000)
    b = a.copy()
    b.loc[0, "monthly_bill"] += 1
    assert fingerprint(a) == fingerprint(make_quarter("2025Q1", n=1000)) != fingerprint(b)


def test_holdout_is_disjoint_from_training():
    q2 = make_quarter("2025Q2", n=2000)
    pool, holdout = split(q2, seed=99)
    train, _ = split(pool)
    assert not set(train.index) & set(holdout.index)


def test_tuning_logs_one_child_run_per_candidate(result):
    assert result["q1_tuning"]["children"] == 7


def test_q1_champion_loses_prepaid_accuracy_on_q2(result):
    assert result["champion_on_q2_data"]["auc_prepaid"] < result["champion_on_q1_data"]["auc_prepaid"]


def test_gate_blocks_a_candidate_with_a_segment_regression(result):
    assert result["gate_lean_candidate"]["decision"].startswith("segment regression")
    assert result["gate_tuned_candidate"]["decision"].startswith("segment regression")


def test_override_is_recorded_and_rollback_works(result):
    assert result["override"] == "promoted by override"
    assert "promotion.override" in result["override_tags"]
    assert result["aliases_after_q2"]["previous"] == result["rollback_to"]


def test_a_logged_run_reproduces_exactly(result):
    r = result["reproduce_q2_best"]
    assert r["same_data_fingerprint"] and r["same_code_version"] and r["logged_auc"] == r["reproduced_auc"]
