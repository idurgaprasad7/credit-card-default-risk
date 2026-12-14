# Tableau dashboard: Credit Card Default Risk

Data source: `tableau/customers_scored.csv` (created by `src/03_model.py`). Publish free on Tableau Public.

## Sheets
1. **KPI tiles**: Customers (COUNT), Default rate (AVG IS_DEFAULT), Avg utilization, % flagged high risk (AVG FLAGGED).
2. **Default rate by utilization band**: bar chart, UTIL_BAND vs AVG(IS_DEFAULT), sorted <30% → 90%+.
3. **Default rate by months delinquent**: line chart, MONTHS_DELINQUENT vs AVG(IS_DEFAULT).
4. **Risk tier mix**: stacked bar of RISK_TIER by LIMIT_BAND.
5. **Segment heat map**: AGE_BAND (rows) × LIMIT_BAND (columns), color = AVG(IS_DEFAULT).
6. **Early-warning list**: table of FLAGGED = 1 customers with UTILIZATION > 0.9 and PAY_RATIO_6M < 0.1, sorted by RISK_SCORE.

## Filters
EDUCATION, MARRIAGE, AGE_BAND, RISK_TIER (apply to all sheets).

## Dashboard layout
KPI tiles across the top; bands and delinquency charts in the middle; heat map and early-warning table at the bottom.
Title: "Credit Card Default Risk — Who is likely to default next month, and why?"
Add one text box with 3 takeaways from your real results (e.g., "Customers 2+ months late default at 3x the average").
