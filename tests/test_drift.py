import numpy as np
import pandas as pd
import pytest

from common.features import FEATURE_NAMES
from monitoring.drift_check import compute_drift, is_drifting


def _frame(rng: np.random.Generator, n: int, shift: float = 0.0) -> pd.DataFrame:
    data = {name: rng.normal(0, 1, n) for name in FEATURE_NAMES}
    data["amount"] = rng.lognormal(3.5 + shift, 0.7, n)
    data["log_amount"] = np.log1p(data["amount"])
    data["is_online"] = (rng.random(n) < 0.35 + shift / 2).astype(float)
    data["is_new_device"] = (rng.random(n) < 0.02).astype(float)
    data["prediction"] = rng.beta(1, 40 - 30 * shift, n)
    return pd.DataFrame(data)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_same_distribution_is_not_drift(rng):
    result = compute_drift(_frame(rng, 4000), _frame(rng, 3000))
    assert not result.dataset_drift
    assert not is_drifting(result)
    assert set(result.features) == set(FEATURE_NAMES)


def test_shifted_distribution_is_drift(rng, tmp_path):
    reference = _frame(rng, 4000)
    current = _frame(rng, 3000, shift=0.6)
    for name in FEATURE_NAMES[4:12]:
        current[name] = current[name] * 2 + 1
    html = tmp_path / "report.html"
    result = compute_drift(reference, current, html_path=str(html))
    assert result.dataset_drift
    assert result.prediction_drift
    assert "amount" in result.drifted_features
    assert result.drift_share >= 0.3
    assert is_drifting(result)
    assert html.stat().st_size > 10_000
