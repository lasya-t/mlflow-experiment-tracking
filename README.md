# mlflow-experiment-tracking

Two quarters in the life of a churn model, tracked with MLflow on a local SQLite store: tuning with nested
runs, a model registry with `champion` / `challenger` / `previous` aliases, a promotion gate that checks
customer segments as well as the overall score, an auditable manual override, rollback, and a check that a
logged run can be rebuilt exactly from what MLflow recorded.

## What every run records

- **Parameters** (model type, hyperparameters, feature list, seed) and **metrics**: validation AUC overall
  and per segment (prepaid / postpaid).
- **Tags**: `data.quarter`, `data.fingerprint` (a content hash of the training data), `data.rows`, and
  `code.version` (a hash of the training code). These answer "which data and which code produced this model?"
- **The model**, with a signature and input example, registered under `churn` when it's a candidate.

## The scenario (`PYTHONPATH=src python -m mltrack`)

**Q1.** A tuning parent run holds 7 nested runs (a logistic-regression baseline and 6 gradient-boosting
settings). The best, logistic regression with AUC 0.718, is registered as version 1 and becomes
`champion`.

**Q2 data arrives.** Prepaid grows from 25% to 45% of customers, and a competitor's cheap prepaid plan
pulls away light-data prepaid users. The Q1 champion's **prepaid AUC drops from 0.676 to 0.659**. Its overall
AUC actually rises (0.718 → 0.737) because the mix changed, a reminder to look at segments.

**Two Q2 candidates face the gate.** The gate scores the candidate and the champion on the same Q2 holdout.
To promote, overall AUC must improve by ≥ 0.005 and no segment may lose more than 0.01.

| Candidate | Overall | Postpaid | Prepaid | Gate |
|---|---|---|---|---|
| champion (Q1 logistic) | 0.737 | 0.679 | 0.659 | – |
| "lean" retrain without the plan-type feature | 0.728 | **0.620** | 0.696 | blocked: postpaid −0.060 |
| tuned GBM on Q2 | **0.756** | 0.662 | **0.714** | blocked: postpaid −0.017 |

The tuned model is better overall and much better where churn moved (prepaid +0.055), but it's slightly
worse for postpaid customers. That's a trade-off for a person to decide. The gate stops it, and a promotion
with `override_reason` records the decision on the model version:

```
promotion.override  = accept -0.017 postpaid AUC for +0.055 prepaid, where Q2 churn moved; review postpaid next quarter
promotion.gate_said = segment regression {'auc_postpaid': 0.017}
```

Aliases afterwards: `champion` → v3, `previous` → v1. Rolling back is one alias move.

**Reproducing a run.** `reproduce(run_id)` reads the logged parameters, checks the data fingerprint and
code version, retrains, and compares: logged AUC **0.760926**, reproduced **0.760926**.

## Two mistakes in my own pipeline

- **The holdout overlapped the training data.** In the first version, the Q2 holdout was a different random
  split of the same rows the candidates were trained on. The deeper "lean" model, which memorises more,
  scored 0.783 and got promoted. Once the holdout was cut out before any training, it scored 0.728 and was
  blocked. A gate is only as honest as its holdout.
- **MLflow 3 refused to save the model.** It now saves scikit-learn models with skops instead of pickle,
  and won't accept HistGradientBoosting's tree type unless told to, because a tampered file could crash the
  process when it's loaded. The fix trusts exactly that one type (`train.TRUSTED`), since we trained the
  models ourselves, rather than turning the check off.

## Run

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m mltrack                       # ~20 s, writes mlflow.db (git-ignored)
mlflow ui --backend-store-uri sqlite:///mlflow.db      # browse runs, nested tuning, registry aliases
pytest -q
```
