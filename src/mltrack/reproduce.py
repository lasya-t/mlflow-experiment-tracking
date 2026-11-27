"""Rebuild a logged run from what MLflow recorded and check that it gives the same numbers."""
from __future__ import annotations

import mlflow

from mltrack.data import fingerprint, make_quarter
from mltrack.train import code_version, fit_and_log


def reproduce(run_id: str, data=None) -> dict:
    run = mlflow.get_run(run_id)
    p, tags = run.data.params, run.data.tags
    df = data if data is not None else make_quarter(tags["data.quarter"])
    same_data = fingerprint(df) == tags["data.fingerprint"]
    kind = p["model"]
    params = {k: (None if v == "None" else float(v) if "." in v else int(v))
              for k, v in p.items() if k not in ("model", "features", "seed")}
    with mlflow.start_run(run_name=f"reproduce-{run_id[:8]}"):
        mlflow.set_tag("reproduces", run_id)
        new = fit_and_log(df, tags["data.quarter"], kind, params, p["features"].split(","), seed=int(p["seed"]))
    return {"same_data_fingerprint": same_data, "same_code_version": code_version() == tags["code.version"],
            "logged_auc": round(run.data.metrics["auc"], 6), "reproduced_auc": round(new["auc"], 6)}
