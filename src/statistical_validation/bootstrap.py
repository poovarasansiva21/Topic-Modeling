from typing import Tuple

import numpy as np
import pandas as pd


def bootstrap_confidence_interval(values: pd.Series, confidence: float = 0.95, n_bootstrap: int = 5000) -> Tuple[float, float]:
    values = pd.Series(values).dropna()
    if values.empty:
        return np.nan, np.nan

    rng = np.random.default_rng(42)
    samples = rng.choice(values, size=(n_bootstrap, len(values)), replace=True)
    means = samples.mean(axis=1)
    alpha = 1 - confidence
    lower = np.quantile(means, alpha / 2)
    upper = np.quantile(means, 1 - alpha / 2)
    return float(lower), float(upper)
