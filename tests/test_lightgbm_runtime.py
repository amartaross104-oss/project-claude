"""The real LightGBM must load and train. Other tests never fit a model, so a missing system library (e.g. libgomp on a bare
Ubuntu/Termux image) would otherwise only show up in a live run."""
import numpy as np

from signalbot.model import new_model


def test_lightgbm_really_loads_and_trains():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 5))
    y = (X[:, 0] + rng.normal(scale=0.5, size=600) > 0).astype(int)
    model = new_model(1).fit(X, y)
    p = model.predict_proba(X)
    assert p.shape == (600, 2) and np.allclose(p.sum(axis=1), 1.0)
    assert (model.predict(X) == y).mean() > 0.7                      # it actually learned the simple rule
