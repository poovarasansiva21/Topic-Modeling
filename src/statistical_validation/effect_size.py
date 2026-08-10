from typing import Optional

import pandas as pd


def compute_cohens_d(values_a: pd.Series, values_b: pd.Series) -> Optional[float]:
    values_a = pd.Series(values_a).dropna()
    values_b = pd.Series(values_b).dropna()
    if values_a.empty or values_b.empty:
        return None

    pooled_std = ((values_a.std(ddof=1) ** 2 + values_b.std(ddof=1) ** 2) / 2) ** 0.5
    if pooled_std == 0:
        return None

    return float((values_a.mean() - values_b.mean()) / pooled_std)
