# --- 3.2 Logistic Regression baseline (Member 2) ---
# Same cleaned frame and chronological split as the MLP / HGB comparison.
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
cat_cols = [c for c in X_train.columns if c not in num_cols]

logit_pipe = Pipeline([
    ("prep", ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])),
    ("clf", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")),
]).fit(X_train, y_train)

p_logit = logit_pipe.predict_proba(X_valid)[:, 1]


def cost_at(y_true, y_prob, thr=0.2):
    """Published cost: (4*FN + FP) / n at a fixed threshold."""
    pred = (np.asarray(y_prob) >= thr).astype(int)
    y_true = np.asarray(y_true)
    fn = int(((y_true == 1) & (pred == 0)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    return (4 * fn + fp) / len(y_true)


logit_metrics = {
    "auc": round(roc_auc_score(y_valid, p_logit), 6),
    "recall_at_15": round(recall_at_top_pct(y_valid, p_logit, valid_trip_ids), 6),
    "brier": round(brier_score_loss(y_valid, p_logit), 6),
    "cost": round(cost_at(y_valid, p_logit), 6),
}
print("Logistic baseline:", logit_metrics)

# Regularisation sweep: flat within 0.001, so C is not a sensitive choice.
c_sweep = []
for C in [0.01, 0.1, 0.5, 1.0, 5.0]:
    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])),
        ("clf", LogisticRegression(C=C, max_iter=1000)),
    ]).fit(X_train, y_train)
    pr = pipe.predict_proba(X_valid)[:, 1]
    c_sweep.append({
        "C": C,
        "auc": round(roc_auc_score(y_valid, pr), 4),
        "recall_at_15": round(recall_at_top_pct(y_valid, pr, valid_trip_ids), 4),
        "brier": round(brier_score_loss(y_valid, pr), 4),
    })
print("\nC sweep:")
print(pd.DataFrame(c_sweep).to_string(index=False))

# Threshold sweep: a decision knob, not a model knob. Minimum cost is at 0.20.
thr_rows = []
for thr in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
    pred = (p_logit >= thr).astype(int)
    tp = int(((y_valid == 1) & (pred == 1)).sum())
    fp = int(((y_valid == 0) & (pred == 1)).sum())
    fn = int(((y_valid == 1) & (pred == 0)).sum())
    thr_rows.append({
        "threshold": thr,
        "precision": round(tp / max(tp + fp, 1), 3),
        "recall": round(tp / max(tp + fn, 1), 3),
        "flagged": int(pred.sum()),
        "cost": round(cost_at(y_valid, p_logit, thr), 4),
    })
print("\nThreshold sweep:")
print(pd.DataFrame(thr_rows).to_string(index=False))

with open("results.json", "r") as f:
    results = json.load(f)
results["validation"]["logistic"] = logit_metrics
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

logit_metrics
