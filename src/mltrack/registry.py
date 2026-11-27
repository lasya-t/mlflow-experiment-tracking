"""Champion / challenger with a promotion gate that looks at segments, not just the headline number."""
from __future__ import annotations

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mltrack.data import FEATURES


def score(model_uri: str, df: pd.DataFrame) -> dict:
    model = mlflow.sklearn.load_model(model_uri)
    feats = [c for c in FEATURES if c in model.feature_names_in_] if hasattr(model, "feature_names_in_") else FEATURES
    p = model.predict_proba(df[feats])[:, 1]
    out = {"auc": float(roc_auc_score(df.churned, p))}
    for s in np.unique(df.segment):
        m = df.segment.to_numpy() == s
        out[f"auc_{s}"] = float(roc_auc_score(df.churned[m], p[m]))
    return out


def promote(name: str, candidate_version: str, holdout: pd.DataFrame, min_gain: float = 0.005,
            max_segment_drop: float = 0.01) -> dict:
    """Compare the candidate and the current champion on the same fresh holdout. Promote only if overall AUC
    improves by `min_gain` and no segment loses more than `max_segment_drop`; otherwise it stays challenger."""
    client = mlflow.MlflowClient()
    cand = score(f"models:/{name}/{candidate_version}", holdout)
    try:
        champ_v = client.get_model_version_by_alias(name, "champion").version
    except mlflow.exceptions.MlflowException:
        client.set_registered_model_alias(name, "champion", candidate_version)
        return {"decision": "promoted (first champion)", "candidate": cand}
    champ = score(f"models:/{name}@champion", holdout)
    gain = cand["auc"] - champ["auc"]
    drops = {k: round(champ[k] - cand[k], 4) for k in champ if k.startswith("auc_") and champ[k] - cand[k] > max_segment_drop}
    ok = gain >= min_gain and not drops
    if ok:
        client.set_registered_model_alias(name, "previous", champ_v)
        client.set_registered_model_alias(name, "champion", candidate_version)
    else:
        client.set_registered_model_alias(name, "challenger", candidate_version)
    reason = "promoted" if ok else ("segment regression " + str(drops) if drops else f"gain {gain:.4f} < {min_gain}")
    return {"decision": reason, "champion_version": champ_v, "candidate_version": candidate_version,
            "champion": {k: round(v, 4) for k, v in champ.items()}, "candidate": {k: round(v, 4) for k, v in cand.items()}}


def rollback(name: str) -> str:
    client = mlflow.MlflowClient()
    prev = client.get_model_version_by_alias(name, "previous").version
    client.set_registered_model_alias(name, "champion", prev)
    return prev
