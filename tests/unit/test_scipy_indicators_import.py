"""Regression: scipy/numpy stack must import core.indicators (batch boot)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def test_scipy_linregress_and_r_squared_import():
    """Guard against broken scipy installs (xp_capabilities out_of_scope)."""
    from scipy.stats import linregress

    x = np.arange(10, dtype=float)
    y = 2.0 * x + 1.0
    slope, intercept, r_value, *_ = linregress(x, y)
    assert abs(slope - 2.0) < 1e-9
    assert abs(intercept - 1.0) < 1e-9
    assert abs(r_value - 1.0) < 1e-9

    from core.indicators import r_squared_3m

    # r_squared_3m expects a price DataFrame (columns = symbols); must not raise on import path
    frame = pd.DataFrame({"AAA": y})
    out = r_squared_3m(frame)
    assert out is not None
