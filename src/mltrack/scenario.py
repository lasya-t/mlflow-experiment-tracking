"""Two quarters of model life in one script: tune, register, drift, challenge, gate, roll back, reproduce."""
from __future__ import annotations

import mlflow

from mltrack.data import FEATURES, make_quarter, split
from mltrack.registry import promote, rollback, score
from mltrack.reproduce import reproduce
from mltrack.train import fit_and_log, tune

MODEL = "churn"


def run(tracking_uri: str) -> dict:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("churn-model")
    out = {}
    q1 = make_quarter("2025Q1")
    t1 = tune(q1, "2025Q1", MODEL)
    out["q1_tuning"] = {k: t1[k] for k in ("kind", "params", "children", "auc")}
    v1 = mlflow.MlflowClient().search_model_versions(f"name='{MODEL}'")[0].version
    q2_all = make_quarter("2025Q2")
    # the holdout is cut out first and never used for training or tuning: gates must judge on unseen rows
    q2, q2_holdout = split(q2_all, seed=99)
    out["q1_gate"] = promote(MODEL, v1, q2_holdout)["decision"]
    out["champion_on_q1_data"] = {k: round(v, 4) for k, v in score(f"models:/{MODEL}@champion", split(q1)[1]).items()}
    out["champion_on_q2_data"] = {k: round(v, 4) for k, v in score(f"models:/{MODEL}@champion", q2_holdout).items()}
    # a "simpler" retrain someone proposes: drop the plan type feature
    lean = [f for f in FEATURES if f != "is_prepaid"]
    with mlflow.start_run(run_name="q2-lean-no-plan-type"):
        fit_and_log(q2, "2025Q2", "gbm", {"max_depth": 6, "learning_rate": 0.1, "max_iter": 200}, lean,
                    register_as=MODEL)
    v_lean = _latest(MODEL)
    out["gate_lean_candidate"] = promote(MODEL, v_lean, q2_holdout)
    t2 = tune(q2, "2025Q2", MODEL)
    v2 = _latest(MODEL)
    out["q2_tuning"] = {k: t2[k] for k in ("kind", "params", "auc")}
    out["gate_tuned_candidate"] = promote(MODEL, v2, q2_holdout)
    out["override"] = promote(MODEL, v2, q2_holdout, override_reason=(
        "accept -0.017 postpaid AUC for +0.055 prepaid, where Q2 churn moved; review postpaid next quarter"))["decision"]
    out["override_tags"] = mlflow.MlflowClient().get_model_version(MODEL, v2).tags
    out["aliases_after_q2"] = {a: _alias(MODEL, a) for a in ("champion", "previous", "challenger")}
    if out["aliases_after_q2"]["previous"]:
        champion = out["aliases_after_q2"]["champion"]
        out["rollback_to"] = rollback(MODEL)
        mlflow.MlflowClient().set_registered_model_alias(MODEL, "champion", champion)  # and forward again
    out["reproduce_q2_best"] = reproduce(t2["run_id"], q2)
    return out


def _latest(name: str) -> str:
    return str(max(int(v.version) for v in mlflow.MlflowClient().search_model_versions(f"name='{name}'")))


def _alias(name: str, alias: str) -> str | None:
    try:
        return mlflow.MlflowClient().get_model_version_by_alias(name, alias).version
    except mlflow.exceptions.MlflowException:
        return None
