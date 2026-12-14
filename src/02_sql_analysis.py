"""Run sql/analysis.sql against data/credit.db and save each result for the report and Tableau."""
import sqlite3, pandas as pd, pathlib
sql = pathlib.Path("sql/analysis.sql").read_text()
queries = [q.strip() for q in sql.split(";") if "SELECT" in q.upper()]
names = ["portfolio_overview", "default_by_utilization", "default_by_delinquency", "top_risk_segments", "early_warning_list"]
out = pathlib.Path("reports"); out.mkdir(exist_ok=True)
with sqlite3.connect("data/credit.db") as con:
    for name, q in zip(names, queries):
        res = pd.read_sql(q, con); res.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name} ==\n{res.to_string(index=False)}")
