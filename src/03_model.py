"""Train and evaluate default-risk models, pick a business threshold, and score every customer."""
import pandas as pd, numpy as np, json, pathlib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve, precision_score, recall_score, confusion_matrix
from sklearn.inspection import permutation_importance

df = pd.read_csv("data/customers_clean.csv")
features = ["LIMIT_BAL", "AGE", "EDUCATION", "MARRIAGE", "UTILIZATION", "AVG_UTIL_6M", "PAY_RATIO_6M",
            "MONTHS_DELINQUENT", "MAX_DELAY"] + [f"PAY_{i}" for i in range(1, 7)] \
           + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]
# SEX is left out on purpose: protected attributes should not drive credit decisions.
X, y = df[features], df["IS_DEFAULT"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=7)

models = {
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=7),
}
results, probs = {}, {}
for name, m in models.items():
    m.fit(X_tr, y_tr); p = m.predict_proba(X_te)[:, 1]; probs[name] = p
    fpr, tpr, _ = roc_curve(y_te, p)
    results[name] = {"auc": round(roc_auc_score(y_te, p), 3), "ks": round(float(np.max(tpr - fpr)), 3)}
    print(f"{name}: AUC={results[name]['auc']}  KS={results[name]['ks']}")

best = max(results, key=lambda k: results[k]["auc"]); p = probs[best]
# Business threshold: a missed default costs ~5x a wrongly flagged good customer (assumption, editable)
COST_FN, COST_FP = 5, 1
grid = np.linspace(0.05, 0.95, 91)
costs = [COST_FN * ((p < t) & (y_te == 1)).sum() + COST_FP * ((p >= t) & (y_te == 0)).sum() for t in grid]
thr = float(grid[int(np.argmin(costs))]); pred = (p >= thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
results["chosen_model"] = best
results["threshold"] = round(thr, 2)
results["precision"] = round(precision_score(y_te, pred), 3)
results["recall_defaulters_caught"] = round(recall_score(y_te, pred), 3)
results["flagged_share"] = round(pred.mean(), 3)
results["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

# Risk deciles: share of defaults captured in the riskiest 10% / 20% of customers
order = np.argsort(-p); y_sorted = y_te.values[order]
results["defaults_in_top_10pct"] = round(y_sorted[: len(y_sorted) // 10].sum() / y_sorted.sum(), 3)
results["defaults_in_top_20pct"] = round(y_sorted[: len(y_sorted) // 5].sum() / y_sorted.sum(), 3)

imp = permutation_importance(models[best], X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=7)
top = pd.Series(imp.importances_mean, index=features).sort_values(ascending=False).head(10)
results["top_drivers"] = {k: round(float(v), 4) for k, v in top.items()}

out = pathlib.Path("reports"); out.mkdir(exist_ok=True)
json.dump(results, open(out / "model_metrics.json", "w"), indent=2)
fig, ax = plt.subplots(figsize=(6, 5))
for name in models:
    fpr, tpr, _ = roc_curve(y_te, probs[name]); ax.plot(fpr, tpr, label=f"{name} (AUC {results[name]['auc']})")
ax.plot([0, 1], [0, 1], "--", color="grey"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curve: credit card default"); ax.legend(); fig.tight_layout(); fig.savefig(out / "roc_curve.png", dpi=150)
fig, ax = plt.subplots(figsize=(6, 4)); top[::-1].plot.barh(ax=ax, color="#2f6db5")
ax.set_title("Top drivers of default (permutation importance)"); fig.tight_layout(); fig.savefig(out / "top_drivers.png", dpi=150)

# Score all customers for the Tableau dashboard
df["RISK_SCORE"] = models[best].predict_proba(df[features])[:, 1].round(4)
df["RISK_TIER"] = pd.cut(df["RISK_SCORE"], [0, .2, .4, .6, 1.01], labels=["Low", "Medium", "High", "Very high"], include_lowest=True).astype(str)
df["FLAGGED"] = (df["RISK_SCORE"] >= thr).astype(int)
df.to_csv("tableau/customers_scored.csv", index=False)
print(json.dumps(results, indent=2))
