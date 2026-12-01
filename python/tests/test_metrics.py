# %% Unit tests for metric functions (run: pytest -q python/tests)
import numpy as np
import pytest


def mape(y, yhat):
    y = np.asarray(y, float)
    if np.any(y == 0):
        raise ValueError("MAPE undefined when y contains 0")
    return float(100 * np.mean(np.abs((y - yhat) / y)))


def test_mape_known_value():
    assert mape([100, 200], [110, 180]) == pytest.approx(10.0)


def test_mape_rejects_zero():
    with pytest.raises(ValueError):
        mape([0, 1], [1, 1])


def test_clean_data_has_unique_ids():
    import pandas as pd

    df = pd.read_csv("data/customers_clean.csv")
    assert df["customer_id"].is_unique
    assert (df["monthly_spend"] >= 0).all()
