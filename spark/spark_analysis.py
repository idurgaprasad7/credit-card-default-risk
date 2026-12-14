"""PySpark version of the credit card default analysis: cleaning, features, segment SQL and an MLlib model.
Run locally (pip install pyspark, Java 17) or paste into a free Databricks notebook."""
from pyspark.sql import SparkSession, functions as F, Window
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml import Pipeline

spark = SparkSession.builder.appName("credit-default-risk").getOrCreate()
df = (spark.read.csv("data/UCI_Credit_Card.csv", header=True, inferSchema=True)
      .withColumnRenamed("default.payment.next.month", "IS_DEFAULT")
      .withColumnRenamed("PAY_0", "PAY_1"))

# Clean undocumented category codes
df = (df.withColumn("EDUCATION", F.when(F.col("EDUCATION").isin(0, 5, 6), 4).otherwise(F.col("EDUCATION")))
        .withColumn("MARRIAGE", F.when(F.col("MARRIAGE") == 0, 3).otherwise(F.col("MARRIAGE"))))

bills = [F.col(f"BILL_AMT{i}") for i in range(1, 7)]
pays = [F.col(f"PAY_AMT{i}") for i in range(1, 7)]
delays = [F.col(f"PAY_{i}") for i in range(1, 7)]
df = (df.withColumn("UTILIZATION", F.least(F.greatest(F.col("BILL_AMT1") / F.col("LIMIT_BAL"), F.lit(-1.0)), F.lit(3.0)))
        .withColumn("AVG_UTIL_6M", (sum(bills) / 6) / F.col("LIMIT_BAL"))
        .withColumn("PAID_6M", sum(pays))
        .withColumn("BILLED_6M", sum(F.greatest(b, F.lit(0)) for b in bills))
        .withColumn("PAY_RATIO_6M", F.when(F.col("BILLED_6M") > 0, F.least(F.col("PAID_6M") / F.col("BILLED_6M"), F.lit(5.0))).otherwise(1.0))
        .withColumn("MONTHS_DELINQUENT", sum(F.when(d > 0, 1).otherwise(0) for d in delays))
        .withColumn("MAX_DELAY", F.greatest(F.greatest(*delays), F.lit(0)))
        .withColumn("UTIL_BAND", F.when(F.col("UTILIZATION") < .3, "<30%").when(F.col("UTILIZATION") < .6, "30-60%")
                                  .when(F.col("UTILIZATION") < .9, "60-90%").otherwise("90%+")))

# Segment analysis with Spark SQL and window functions
df.createOrReplaceTempView("customers")
spark.sql("""
  SELECT UTIL_BAND, COUNT(*) AS customers, ROUND(AVG(IS_DEFAULT) * 100, 1) AS default_rate_pct
  FROM customers GROUP BY UTIL_BAND ORDER BY default_rate_pct DESC""").show()
seg = (df.groupBy("MONTHS_DELINQUENT").agg(F.count("*").alias("customers"), F.avg("IS_DEFAULT").alias("dr"))
         .withColumn("lift_vs_avg", F.round(F.col("dr") / F.avg("dr").over(Window.partitionBy()), 2))
         .orderBy("MONTHS_DELINQUENT"))
seg.show()

# Model with Spark MLlib
features = ["LIMIT_BAL", "AGE", "EDUCATION", "MARRIAGE", "UTILIZATION", "AVG_UTIL_6M", "PAY_RATIO_6M",
            "MONTHS_DELINQUENT", "MAX_DELAY"] + [f"PAY_{i}" for i in range(1, 7)] \
           + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]
train, test = df.randomSplit([0.75, 0.25], seed=7)
assembler = VectorAssembler(inputCols=features, outputCol="raw")
scaler = StandardScaler(inputCol="raw", outputCol="features")
evaluator = BinaryClassificationEvaluator(labelCol="IS_DEFAULT", metricName="areaUnderROC")
for name, clf in [("logistic_regression", LogisticRegression(labelCol="IS_DEFAULT", maxIter=100)),
                  ("gbt", GBTClassifier(labelCol="IS_DEFAULT", maxIter=60, maxDepth=4, seed=7))]:
    model = Pipeline(stages=[assembler, scaler, clf]).fit(train)
    print(f"{name} test AUC: {evaluator.evaluate(model.transform(test)):.3f}")

(df.select("ID", "LIMIT_BAL", "UTILIZATION", "PAY_RATIO_6M", "MONTHS_DELINQUENT", "UTIL_BAND", "IS_DEFAULT")
   .coalesce(1).write.mode("overwrite").option("header", True).csv("reports/spark_features"))
spark.stop()
