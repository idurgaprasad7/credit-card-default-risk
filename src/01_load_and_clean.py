"""Load the UCI 'Default of Credit Card Clients' data, clean it, add features, save to SQLite."""
import pandas as pd, numpy as np, sqlite3, pathlib

DATA = pathlib.Path("data")
csv, xls = DATA / "UCI_Credit_Card.csv", DATA / "default of credit card clients.xls"
if csv.exists():
    df = pd.read_csv(csv)
elif xls.exists():
    df = pd.read_excel(xls, header=1)
else:
    raise SystemExit("Put UCI_Credit_Card.csv (Kaggle) or the UCI .xls file in data/ first. See README.")

df = df.rename(columns={"default.payment.next.month": "IS_DEFAULT", "default payment next month": "IS_DEFAULT", "PAY_0": "PAY_1"})
# Clean undocumented category codes
df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})   # 1 grad school, 2 university, 3 high school, 4 other
df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})                    # 1 married, 2 single, 3 other

bill = [f"BILL_AMT{i}" for i in range(1, 7)]; pay = [f"PAY_AMT{i}" for i in range(1, 7)]; delay = [f"PAY_{i}" for i in range(1, 7)]
df["UTILIZATION"] = (df["BILL_AMT1"] / df["LIMIT_BAL"]).clip(-1, 3)
df["AVG_UTIL_6M"] = (df[bill].mean(axis=1) / df["LIMIT_BAL"]).clip(-1, 3)
df["PAY_RATIO_6M"] = (df[pay].sum(axis=1) / df[bill].clip(lower=0).sum(axis=1).replace(0, np.nan)).fillna(1).clip(0, 5)
df["MONTHS_DELINQUENT"] = (df[delay] > 0).sum(axis=1)
df["MAX_DELAY"] = df[delay].max(axis=1).clip(lower=0)
df["UTIL_BAND"] = pd.cut(df["UTILIZATION"], [-np.inf, .3, .6, .9, np.inf], labels=["<30%", "30-60%", "60-90%", "90%+"]).astype(str)
df["AGE_BAND"] = pd.cut(df["AGE"], [0, 29, 39, 49, 59, 120], labels=["<30", "30-39", "40-49", "50-59", "60+"]).astype(str)
df["LIMIT_BAND"] = pd.qcut(df["LIMIT_BAL"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"], duplicates="drop").astype(str)

assert df["ID"].is_unique, "duplicate customer IDs"
assert df["IS_DEFAULT"].isin([0, 1]).all(), "target must be 0/1"
print(f"Rows: {len(df):,} | default rate: {df.IS_DEFAULT.mean():.1%}")

with sqlite3.connect(DATA / "credit.db") as con:
    df.to_sql("customers", con, if_exists="replace", index=False)
df.to_csv(DATA / "customers_clean.csv", index=False)
print("Saved data/credit.db (table: customers) and data/customers_clean.csv")
