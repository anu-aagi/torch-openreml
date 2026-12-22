import math

import pandas as pd
import pytest


@pytest.fixture
def slopes():
    # R equivalent: expand.grid(x=-2:2, g=1:8), with the same response expression.
    x = list(range(-2, 3)) * 8
    g = [i // 5 + 1 for i in range(40)]
    y = [
        3 + 1.5 * t + 2 * math.sin(j) + math.cos(j + 1) * t + math.sin(7 * i)
        for i, (t, j) in enumerate(zip(x, g), 1)
    ]
    return pd.DataFrame(dict(x=x, g=g, y=y), index=range(50, 90))
