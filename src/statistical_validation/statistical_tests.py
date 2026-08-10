import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


def summarize_series(values: pd.Series) -> Dict[str, float]:
    values = pd.Series(values).dropna()
    if values.empty:
        return {
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "variance": np.nan,
            "min": np.nan,
            "max": np.nan,
        }
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std(ddof=1)),
        "variance": float(values.var(ddof=1)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def shapiro_test(values: pd.Series) -> Tuple[Optional[float], Optional[float]]:
    values = pd.Series(values).dropna()
    if len(values) < 3:
        return None, None
    try:
        stat, p_value = stats.shapiro(values)
        return float(stat), float(p_value)
    except Exception as exc:
        logger.warning("Shapiro-Wilk test failed: %s", exc)
        return None, None


def paired_test(values_a: pd.Series, values_b: pd.Series) -> Tuple[str, Optional[float], Optional[float]]:
    values_a = pd.Series(values_a).dropna()
    values_b = pd.Series(values_b).dropna()
    if len(values_a) != len(values_b):
        common_length = min(len(values_a), len(values_b))
        values_a = values_a.iloc[:common_length]
        values_b = values_b.iloc[:common_length]
    if len(values_a) < 2:
        return "not_enough_data", None, None

    try:
        stat, p_value = stats.ttest_rel(values_a, values_b)
        return "paired_t_test", float(stat), float(p_value)
    except Exception:
        try:
            stat, p_value = stats.wilcoxon(values_a, values_b)
            return "wilcoxon_signed_rank", float(stat), float(p_value)
        except Exception as exc:
            logger.warning("Paired comparison failed: %s", exc)
            return "not_available", None, None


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


def compute_effect_size(values_a: pd.Series, values_b: pd.Series) -> Optional[float]:
    values_a = pd.Series(values_a).dropna()
    values_b = pd.Series(values_b).dropna()
    if values_a.empty or values_b.empty:
        return None
    pooled_std = np.sqrt(((values_a.std(ddof=1) ** 2) + (values_b.std(ddof=1) ** 2)) / 2)
    if np.isclose(pooled_std, 0):
        return None
    return float((values_a.mean() - values_b.mean()) / pooled_std)


def validate_metric(name: str, values: pd.Series, baseline: Optional[pd.Series] = None) -> Dict[str, object]:
    summary = summarize_series(values)
    shapiro_stat, shapiro_p = shapiro_test(values)

    if baseline is None or baseline.empty:
        test_name = "descriptive_only"
        statistic = None
        p_value = None
        interpretation = "Descriptive statistics only; no paired comparison available."
        ci = bootstrap_confidence_interval(values)
        effect = None
    else:
        if shapiro_p is not None and shapiro_p > 0.05:
            test_name, statistic, p_value = paired_test(values, baseline)
        else:
            test_name, statistic, p_value = paired_test(values, baseline)
        ci = bootstrap_confidence_interval(values)
        effect = compute_effect_size(values, baseline)
        interpretation = interpret_result(p_value, effect)

    return {
        "metric": name,
        "test": test_name,
        "statistic": statistic,
        "p_value": p_value,
        "confidence_interval": f"[{ci[0]:.4f}, {ci[1]:.4f}]",
        "effect_size": effect,
        "interpretation": interpretation,
        **summary,
    }


def interpret_result(p_value: Optional[float], effect_size: Optional[float]) -> str:
    if p_value is None:
        return "Insufficient data for inferential interpretation."
    if p_value < 0.05:
        if effect_size is not None and abs(effect_size) >= 0.8:
            return "Statistically significant with large effect size."
        if effect_size is not None and abs(effect_size) >= 0.5:
            return "Statistically significant with moderate effect size."
        return "Statistically significant with small or unclear effect size."
    return "No statistically significant difference detected."
