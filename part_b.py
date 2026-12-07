"""Part B -- churn prediction you can trust.

Run: python part_b.py   (needs data/clean/ from part_a.py)
Writes outputs/churn_model.joblib and outputs/test_scores.csv.
Order of data use: train (fit everything) -> validation (compare models, pick threshold) -> test (used once, at the end).
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, FEATURES, NUMERIC, build_features

COST_FN, COST_FP = 1200, 300
THRESHOLDS = np.round(np.arange(0.10, 0.901, 0.05), 2)


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    """Median-impute + scale numeric columns; mode-impute + one-hot categorical columns."""
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])


def pipe(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """A Pipeline with the shared preprocessor in front of a model."""
    return Pipeline([("prep", make_preprocessor(numeric, categorical)), ("clf", model)])


def metrics(y, pred):
    """Accuracy, precision, recall and F1 of the churn class."""
    return {"accuracy": round(accuracy_score(y, pred), 3), "precision": round(precision_score(y, pred, zero_division=0), 3),
            "recall": round(recall_score(y, pred), 3), "f1": round(f1_score(y, pred, zero_division=0), 3)}


def cost(y, pred):
    """Business cost: INR 1,200 per missed churner + INR 300 per needless offer."""
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return COST_FN * fn + COST_FP * fp


def main():
    """Run every Part B task in order and print the reported numbers."""
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    df = build_features(subs, rech)
    y = df["churned"]
    print(f"class balance: {int(y.sum())} of {len(y)} churned ({y.mean() * 100:.2f}%)")
    print("recency_days missing:", int(df["recency_days"].isna().sum()))

    # ---- split: test first, then train/validation
    X_rest, X_test, y_rest, y_test = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
    print(f"split rows train/val/test: {len(X_tr)}/{len(X_val)}/{len(X_test)}; churners {y_tr.sum()}/{y_val.sum()}/{y_test.sum()}")

    # ---- leakage experiment
    print("\n=== Leakage experiment (RandomForest, validation)")
    leak = pipe(RandomForestClassifier(n_estimators=100, random_state=42),
                NUMERIC + ["next_cycle_recharge_inr"], CATEGORICAL + ["closure_request_logged"])
    leak.fit(X_tr, y_tr)
    print("with leakage   :", metrics(y_val, leak.predict(X_val)))
    clean_rf = pipe(RandomForestClassifier(n_estimators=100, random_state=42)).fit(X_tr[FEATURES], y_tr)
    print("without leakage:", metrics(y_val, clean_rf.predict(X_val[FEATURES])))

    X_tr, X_val, X_test = X_tr[FEATURES], X_val[FEATURES], X_test[FEATURES]   # leaky columns gone from here on

    # ---- preprocessing facts
    print("\n=== Preprocessing (fit on training rows only)")
    prep = make_preprocessor().fit(X_tr)
    Xt = prep.transform(X_tr)
    num = prep.named_transformers_["num"]
    print("output columns:", Xt.shape[1])
    print("learned median age:", num.named_steps["imputer"].statistics_[NUMERIC.index("age")])
    print(f"scaler mean tenure: {num.named_steps['scaler'].mean_[0]:.2f} vs full-data mean {df['tenure_months'].mean():.2f}")
    dense = Xt.toarray() if hasattr(Xt, "toarray") else Xt
    print("missing after transform:", int(np.isnan(dense).sum()))

    # ---- baseline and simple models
    print("\n=== Baseline and simple models (validation)")
    print("majority baseline:", {"accuracy": round(accuracy_score(y_val, np.zeros(len(y_val))), 3),
                                 "f1": f1_score(y_val, np.zeros(len(y_val)), zero_division=0)})
    lr = pipe(LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    print("logistic regression:", metrics(y_val, lr.predict(X_val)))
    dt = pipe(DecisionTreeClassifier(random_state=42)).fit(X_tr, y_tr)
    for name, m in [("decision tree", dt), ("random forest", clean_rf)]:
        print(f"{name}: train acc {accuracy_score(y_tr, m.predict(X_tr)):.3f}, val F1 {f1_score(y_val, m.predict(X_val)):.3f}")
    print("depth | train_acc | val_f1")
    for d in range(1, 11):
        m = pipe(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(X_tr, y_tr)
        print(f"{d:5d} | {accuracy_score(y_tr, m.predict(X_tr)):.3f}     | {f1_score(y_val, m.predict(X_val)):.3f}")

    # ---- cross-validated tuning
    print("\n=== GridSearchCV (StratifiedKFold 5, scoring f1, training rows only)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs_lr = GridSearchCV(pipe(LogisticRegression(max_iter=1000)), {"clf__C": [0.01, 0.1, 1, 10, 100]}, cv=cv, scoring="f1").fit(X_tr, y_tr)
    rf_grid = {"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8], "clf__max_features": [3, 4, 5]}
    gs_rf = GridSearchCV(pipe(RandomForestClassifier(random_state=42)), rf_grid, cv=cv, scoring="f1").fit(X_tr, y_tr)
    for name, gs in [("logistic regression", gs_lr), ("random forest", gs_rf)]:
        i, n = gs.best_index_, len(gs.cv_results_["params"])
        print(f"{name}: combinations {n}, fits {n * 5}, best {gs.best_params_}, "
              f"CV F1 {gs.cv_results_['mean_test_score'][i]:.3f} (std {gs.cv_results_['std_test_score'][i]:.3f})")
    print("LR CV F1 per C:", dict(zip([p["clf__C"] for p in gs_lr.cv_results_["params"]], gs_lr.cv_results_["mean_test_score"].round(3))))

    # ---- threshold by cost on validation
    print("\n=== Threshold by cost (validation)")
    models, chosen = {"random forest": gs_rf.best_estimator_, "logistic regression": gs_lr.best_estimator_}, {}
    for name, m in models.items():
        p = m.predict_proba(X_val)[:, 1]
        costs = {t: cost(y_val, (p >= t).astype(int)) for t in THRESHOLDS}
        t = min(costs, key=costs.get)
        chosen[name] = (t, costs[t])
        print(f"{name}: " + ", ".join(f"{k:.2f}:{v}" for k, v in costs.items()))
        print(f"  -> cheapest threshold {t:.2f}, validation cost INR {costs[t]:,}")

    # ---- the one look at the test set
    print("\n=== Test set (used once)")
    print(f"no action cost INR {COST_FN * int(y_test.sum()):,}; offer everybody INR {COST_FP * int((y_test == 0).sum()):,}")
    test_res = {}
    for name, m in models.items():
        t = chosen[name][0]
        pred = (m.predict_proba(X_test)[:, 1] >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        test_res[name] = {"threshold": float(t), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                          **metrics(y_test, pred), "cost": int(cost(y_test, pred))}
        print(name, test_res[name])
    best = min(chosen, key=lambda k: chosen[k][1])                 # selected on validation cost, not test
    r = test_res[best]
    print(f"selected: {best} (validation cost INR {chosen[best][1]:,}); test cost {r['cost'] / (COST_FN * y_test.sum()) * 100:.0f}% of no-action")
    assert r["cost"] <= 0.6 * COST_FN * y_test.sum() and r["recall"] >= 0.55 and r["f1"] >= 0.50

    # ---- explain
    print("\n=== Explanation")
    rf = gs_rf.best_estimator_
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)
    print("RF top 5 importances:\n" + imp.head(5).round(3).to_string())
    coef = pd.Series(gs_lr.best_estimator_.named_steps["clf"].coef_[0], index=gs_lr.best_estimator_.named_steps["prep"].get_feature_names_out())
    print("LR coefficients:", coef[["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m",
                                    "num__recency_days", "cat__auto_renew_No", "cat__payment_mode_Cash"]].round(2).to_dict())

    # ---- persist and score
    model = models[best]
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(model, "outputs/churn_model.joblib")
    reloaded = joblib.load("outputs/churn_model.joblib")
    assert (reloaded.predict_proba(X_test) == model.predict_proba(X_test)).all()
    print("\nreloaded model reproduces test probabilities exactly: True")
    ids = df.loc[X_test.index, "subscriber_id"]
    pd.DataFrame({"subscriber_id": ids, "churn_probability": model.predict_proba(X_test)[:, 1].round(6), "churned": y_test}) \
        .to_csv("outputs/test_scores.csv", index=False)
    json.dump({"selected_model": best, "threshold": float(chosen[best][0])}, open("outputs/model_meta.json", "w"), indent=2)
    print("wrote outputs/churn_model.joblib and outputs/test_scores.csv (480 rows)")


if __name__ == "__main__":
    main()
