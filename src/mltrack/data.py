"""Quarterly churn training sets. In Q2 the prepaid share grows and prepaid customers churn for new reasons
(a competitor's prepaid offer hits people with low data use), so a Q1 model goes stale."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

FEATURES = ["tenure_months", "monthly_bill", "data_gb", "support_calls", "is_prepaid", "autopay"]


def make_quarter(quarter: str, n: int = 20_000, seed: int | None = None) -> pd.DataFrame:
    q2 = quarter == "2025Q2"
    rng = np.random.default_rng(seed if seed is not None else (2 if q2 else 1))
    prepaid = rng.random(n) < (0.45 if q2 else 0.25)
    df = pd.DataFrame({
        "tenure_months": rng.gamma(2, 15, n).round(1),
        "monthly_bill": np.where(prepaid, rng.normal(40, 10, n), rng.normal(80, 20, n)).round(2),
        "data_gb": rng.lognormal(2.3, 0.8, n).round(2),
        "support_calls": rng.poisson(1.0, n),
        "is_prepaid": prepaid.astype(int),
        "autopay": (rng.random(n) < np.where(prepaid, 0.2, 0.6)).astype(int),
    })
    logit = (-2.0 - 0.025 * df.tenure_months + 0.35 * df.support_calls - 0.7 * df.autopay + 0.8 * df.is_prepaid
             + 0.004 * (df.monthly_bill - 60))
    if q2:  # new: a competitor's cheap prepaid plan pulls away light-data prepaid users
        logit += 1.6 * df.is_prepaid * (df.data_gb < 6)
    df["churned"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df["segment"] = np.where(prepaid, "prepaid", "postpaid")
    return df


def fingerprint(df: pd.DataFrame) -> str:
    """Content hash of the training data, logged with every run so 'which data?' always has an answer."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()).hexdigest()[:16]


def split(df: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = np.random.default_rng(seed).random(len(df)) < 0.75
    return df[m], df[~m]
