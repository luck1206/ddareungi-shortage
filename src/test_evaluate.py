import pandas as pd
from src.evaluate import evaluate

ex = pd.DataFrame({
    "date": ["2025-01-01"] * 10,
    "y":    [1, 0, 1, 0, 1, 0, 0, 0, 0, 0],
    "score":  [.9, .8, .7, .6, .4, .3, .2, .2, .1, .1],
})
r = evaluate(ex, "예시", threshold=0.5, k=2)
for k, v in r.items():
    print(k, v)