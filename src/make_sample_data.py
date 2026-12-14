"""Create a small synthetic file with the same columns as the UCI dataset.
Only for testing the pipeline before downloading the real data."""
import numpy as np, pandas as pd, pathlib
rng = np.random.default_rng(42); n = 5000
df = pd.DataFrame({"ID": range(1, n + 1),
    "LIMIT_BAL": rng.choice([20000, 50000, 100000, 200000, 360000, 500000], n),
    "SEX": rng.integers(1, 3, n), "EDUCATION": rng.integers(1, 5, n),
    "MARRIAGE": rng.integers(1, 4, n), "AGE": rng.integers(21, 70, n)})
for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
    df[c] = rng.choice([-1, 0, 1, 2, 3], n, p=[.2, .5, .15, .1, .05])
for i in range(1, 7):
    df[f"BILL_AMT{i}"] = (df.LIMIT_BAL * rng.uniform(0, 1, n)).round()
    df[f"PAY_AMT{i}"] = (df[f"BILL_AMT{i}"] * rng.uniform(0, .3, n)).round()
logit = -1.6 + 0.8 * df.PAY_0.clip(lower=0) + 1.2 * (df.BILL_AMT1 / df.LIMIT_BAL) - 0.3 * (df.LIMIT_BAL > 200000)
df["default.payment.next.month"] = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-logit))).astype(int)
pathlib.Path("data").mkdir(exist_ok=True); df.to_csv("data/UCI_Credit_Card.csv", index=False)
print("Wrote data/UCI_Credit_Card.csv (synthetic sample,", n, "rows)")
