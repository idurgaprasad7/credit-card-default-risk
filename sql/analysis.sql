-- Credit card default risk: segment analysis (SQLite / any ANSI SQL engine)

-- 1. Portfolio overview
SELECT COUNT(*) AS customers,
       ROUND(AVG(IS_DEFAULT) * 100, 1) AS default_rate_pct,
       ROUND(AVG(LIMIT_BAL)) AS avg_credit_limit,
       ROUND(AVG(UTILIZATION) * 100, 1) AS avg_utilization_pct
FROM customers;

-- 2. Default rate by utilization band
SELECT UTIL_BAND, COUNT(*) AS customers, ROUND(AVG(IS_DEFAULT) * 100, 1) AS default_rate_pct
FROM customers GROUP BY UTIL_BAND ORDER BY default_rate_pct DESC;

-- 3. Default rate by months delinquent in the last 6 months
SELECT MONTHS_DELINQUENT, COUNT(*) AS customers, ROUND(AVG(IS_DEFAULT) * 100, 1) AS default_rate_pct
FROM customers GROUP BY MONTHS_DELINQUENT ORDER BY MONTHS_DELINQUENT;

-- 4. Risk lift of each segment vs. the portfolio average (window function)
WITH seg AS (
  SELECT LIMIT_BAND, AGE_BAND, COUNT(*) AS customers, AVG(IS_DEFAULT) AS dr
  FROM customers GROUP BY LIMIT_BAND, AGE_BAND
)
SELECT LIMIT_BAND, AGE_BAND, customers,
       ROUND(dr * 100, 1) AS default_rate_pct,
       ROUND(dr / AVG(dr) OVER (), 2) AS lift_vs_avg,
       RANK() OVER (ORDER BY dr DESC) AS risk_rank
FROM seg WHERE customers >= 50
ORDER BY risk_rank LIMIT 10;

-- 5. Customers paying less than 10% of their bill with utilization above 90%: an early-warning list
SELECT COUNT(*) AS at_risk_customers, ROUND(AVG(IS_DEFAULT) * 100, 1) AS default_rate_pct
FROM customers WHERE PAY_RATIO_6M < 0.10 AND UTILIZATION > 0.90;
