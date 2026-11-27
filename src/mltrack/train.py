"""Train candidates with everything needed to explain and repeat them logged to MLflow."""
from __future__ import annotations

import hashlib
import itertools
import logging
import warnings
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mltrack.data import FEATURES, fingerprint, split

warnings.filterwarnings("ignore")
logging.getLogger("mlflow").setLevel(logging.ERROR)
SRC = Path(__file__).resolve().parent
# MLflow 3 stores sklearn models with skops, which refuses types it can't vouch for. We trained these models
# ourselves, so trust exactly the one type gradient boosting needs, nothing broader.
TRUSTED = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def code_version() -> str:
    """Hash of this package's source, so a run records exactly which code produced it."""
    h = hashlib.sha256()
    for f in sorted(SRC.glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def build(kind: str, params: dict, seed: int = 0):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=params.get("C", 1.0), max_iter=2000))
    return HistGradientBoostingClassifier(max_depth=params.get("max_depth"), learning_rate=params.get("learning_rate", 0.1),
                                          max_iter=params.get("max_iter", 200), random_state=seed)


def segment_auc(y, p, seg) -> dict:
    return {f"auc_{s}": float(roc_auc_score(y[seg == s], p[seg == s])) for s in np.unique(seg)}


def fit_and_log(df: pd.DataFrame, quarter: str, kind: str, params: dict, features: list[str] = FEATURES,
                register_as: str | None = None, seed: int = 0) -> dict:
    """One training run. Logs params, data fingerprint, code version, overall and per-segment AUC, and the model."""
    train, valid = split(df, seed)
    model = build(kind, params, seed).fit(train[features], train.churned)
    p = model.predict_proba(valid[features])[:, 1]
    metrics = {"auc": float(roc_auc_score(valid.churned, p)),
               **segment_auc(valid.churned.to_numpy(), p, valid.segment.to_numpy())}
    mlflow.log_params({"model": kind, **params, "features": ",".join(features), "seed": seed})
    mlflow.set_tags({"data.quarter": quarter, "data.fingerprint": fingerprint(df), "data.rows": len(df),
                     "code.version": code_version()})
    mlflow.log_metrics(metrics)
    info = None
    if register_as:
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name=register_as,
                                        skops_trusted_types=TRUSTED,
                                        signature=infer_signature(valid[features], p), input_example=valid[features].head(3))
    return {"run_id": mlflow.active_run().info.run_id, **metrics, "model_uri": info.model_uri if info else None}


GRID = {"max_depth": [3, 6, None], "learning_rate": [0.05, 0.1], "max_iter": [200]}


def tune(df: pd.DataFrame, quarter: str, model_name: str, features: list[str] = FEATURES) -> dict:
    """Parent run with one nested run per grid point; the best is refit and registered."""
    results = []
    with mlflow.start_run(run_name=f"tune-gbm-{quarter}"):
        mlflow.set_tag("data.quarter", quarter)
        with mlflow.start_run(run_name="logreg-baseline", nested=True):
            results.append(("logreg", {"C": 1.0}, fit_and_log(df, quarter, "logreg", {"C": 1.0}, features)))
        for values in itertools.product(*GRID.values()):
            params = dict(zip(GRID, values))
            with mlflow.start_run(run_name=f"gbm-{params}", nested=True):
                results.append(("gbm", params, fit_and_log(df, quarter, "gbm", params, features)))
        kind, params, best = max(results, key=lambda r: r[2]["auc"])
        mlflow.log_metric("best_auc", best["auc"])
        with mlflow.start_run(run_name=f"best-{kind}", nested=True):
            reg = fit_and_log(df, quarter, kind, params, features, register_as=model_name)
    return {"kind": kind, "params": params, "children": len(results), **reg}
