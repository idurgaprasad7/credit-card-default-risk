# Credit Card Default Risk: Who Will Miss Next Month's Payment?

Analysis and risk model for **30,000 credit card customers** (UCI "Default of Credit Card Clients" dataset),
built the way a bank analytics team would: clean the data, find the riskiest segments with SQL,
score every customer with a model, pick a decision threshold based on business cost, and publish a Tableau dashboard.

**Live dashboard:** [Credit Card Default Risk on Tableau Public](https://public.tableau.com/app/profile/durga.prasad.gundepalli/viz/CreditCardDefaultRiskAnalysis_17972854920410/CreditCardDefaultRiskWhoWillMissNextMonthsPayment)

**Tools:** SQL (SQLite, window functions) · Python (pandas, scikit-learn) · PySpark (Spark SQL, MLlib) · Tableau

## Business questions
1. What share of customers default, and which segments (utilization, payment history, credit limit, age) are riskiest?
2. Can we rank customers by risk early enough to act (credit line review, outreach, payment plans)?
3. Where should the "flag for review" cutoff sit, if missing a defaulter costs about 5x more than reviewing a good customer?

## Results (UCI dataset, 30,000 customers, 25% held-out test set)
| Metric | Value |
|---|---|
| Default rate | 22.1% |
| Default rate: never late vs late all 6 months | 11.7% vs 70.3% |
| Default rate by utilization: <30% vs 60-90% | 18.3% vs 27.6% |
| Riskiest segment (lowest credit-limit quartile, age 40-49) | 32.8% default, 1.38x the average |
| Best model | Gradient boosting, AUC 0.802, KS 0.461 (logistic regression: AUC 0.771) |
| Defaults captured in the riskiest 20% / 10% of customers | 53.9% / 32.9% |
| At the cost-based cutoff (missed default = 5x a false alarm) | catches 81% of defaulters while flagging 49.5% of customers for review |
| Top drivers | Worst payment delay, most recent payment status, current bill amount, recent payment amounts |

**Key takeaways**
1. Payment history is the strongest signal: each extra late month raises the default rate, from 11.7% (never late) to 70.3% (late all 6 months).
2. Reviewing just the riskiest 20% of customers would reach more than half of next month's defaulters.
3. Low credit-limit customers default about 1.3-1.4x more often across age groups, so limit-increase and outreach rules should weigh limit and payment behavior together.

## Charts

| Model ranking (ROC curve) | What drives default risk |
|---|---|
| ![ROC curve](reports/roc_curve.png) | ![Top drivers](reports/top_drivers.png) |

## How to run
1. Download the data: Kaggle "Default of Credit Card Clients Dataset" → `UCI_Credit_Card.csv`
   (or the UCI .xls file) and put it in `data/`.
2. `pip install -r requirements.txt`
3. `python run_all.py` (cleaning → SQL segment analysis → models and scoring)
4. Optional Spark version: `pip install pyspark` (needs Java 17), then `python spark/spark_analysis.py`,
   or paste it into a free Databricks Community Edition notebook.
5. Build the dashboard from `tableau/customers_scored.csv` using `tableau/dashboard_guide.md`, and publish to Tableau Public.

## Project structure
```
src/01_load_and_clean.py   clean codes, engineer features (utilization, payment ratio, months delinquent), load SQLite
sql/analysis.sql           portfolio KPIs, default by segment, risk lift with window functions, early-warning list
src/02_sql_analysis.py     runs the SQL and saves results to reports/
src/03_model.py            logistic regression vs gradient boosting, AUC/KS, cost-based threshold, risk deciles, drivers
spark/spark_analysis.py    same pipeline in PySpark: Spark SQL segments + MLlib models
tableau/dashboard_guide.md dashboard layout
```

## Notes
- `SEX` is excluded from the model: protected attributes should not drive credit decisions.
- `src/make_sample_data.py` creates synthetic data only to test the code; all reported results must come from the real dataset.
