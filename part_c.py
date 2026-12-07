"""Part C -- segments, spend model and revenue at risk.

Run: python part_c.py   (needs data/clean/ and outputs/test_scores.csv)
Writes outputs/segments.csv and outputs/retention_priority.csv.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEG_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
SPEND_X = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
           "sports_hours_per_week", "channels_watched", "support_calls_90d"]
VIEW = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
K = 4
ACTIONS = {"At-Risk Newcomers": "Onboarding call in the first 3 months plus auto-renew setup",
           "Premium Bingers": "Protect with priority support and early access to new channels",
           "Loyal Mid-tier": "Upsell HD or add-on packs matched to their viewing; low-touch otherwise",
           "Budget Regulars": "Push auto-renew and digital payment; keep price-sensitive offers small"}


def name_segments(profile):
    """Business names: highest churn = At-Risk, highest recharge = Premium, of the rest higher recharge = Loyal Mid-tier."""
    names = {}
    at_risk = profile["churn_rate"].idxmax()
    premium = profile["mean_monthly_recharge"].drop(at_risk).idxmax()
    names[at_risk], names[premium] = "At-Risk Newcomers", "Premium Bingers"
    rest = profile.drop([at_risk, premium]).sort_values("mean_monthly_recharge", ascending=False).index
    names[rest[0]], names[rest[1]] = "Loyal Mid-tier", "Budget Regulars"
    return names


def segments(subs):
    """K-means sweep, chosen-K profile, hand assignment of a new subscriber, and outputs/segments.csv."""
    scaler = StandardScaler().fit(subs[SEG_COLS])
    X = scaler.transform(subs[SEG_COLS])
    print("=== K-means sweep\nK | inertia | silhouette")
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        print(f"{k} | {km.inertia_:8.1f} | {silhouette_score(X, km.labels_):.3f}")
    km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
    s = subs.assign(segment_id=km.labels_)
    profile = s.groupby("segment_id").agg(size=("subscriber_id", "size"), mean_tenure=("tenure_months", "mean"),
                                          mean_hours=("hours_watched_per_week", "mean"),
                                          mean_monthly_recharge=("monthly_recharge_inr", "mean"), churn_rate=("churned", "mean"))
    names = name_segments(profile)
    profile["segment_name"] = profile.index.map(names)
    profile["action"] = profile["segment_name"].map(ACTIONS)
    print(f"\n=== Profile for K={K}\n" + profile.round(3).to_string())

    new = pd.DataFrame([[4, 15, 520]], columns=SEG_COLS)
    z = scaler.transform(new)[0]
    dist = np.sqrt(((km.cluster_centers_ - z) ** 2).sum(axis=1))
    nearest = int(dist.argmin())
    print("\n=== New subscriber (tenure 4, 15 h/week, INR 520)")
    print("scaled:", z.round(3), "| distances:", {i: round(d, 3) for i, d in enumerate(dist)})
    predicted = int(km.predict(scaler.transform(new))[0])
    print(f"nearest by hand: {nearest} ({names[nearest]}); kmeans.predict: {predicted}")
    assert nearest == predicted
    s["segment_name"] = s["segment_id"].map(names)
    s[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
    return s


def spend_model(subs):
    """Correlations, LinearRegression/Ridge/Lasso spend model, Lasso zeros and the coefficient stability test."""
    corr = subs[VIEW].corr()
    print("\n=== Viewing correlations\n" + corr.round(3).to_string())
    pairs = [(a, b, round(corr.loc[a, b], 3)) for i, a in enumerate(VIEW) for b in VIEW[i + 1:] if abs(corr.loc[a, b]) > 0.9]
    print("pairs |r| > 0.9:", pairs)

    stay = subs[subs["churned"] == 0]
    X_tr, X_te, y_tr, y_te = train_test_split(stay[SPEND_X], stay["next_cycle_recharge_inr"], test_size=0.2, random_state=42)
    print(f"\n=== Spend model: train {len(X_tr)}, test {len(X_te)}")
    mk = lambda m: Pipeline([("scaler", StandardScaler()), ("model", m)])
    models = {"LinearRegression": (mk(LinearRegression()).fit(X_tr, y_tr), None)}
    for name, m in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
        gs = GridSearchCV(mk(m), {"model__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_tr, y_tr)
        models[name] = (gs.best_estimator_, gs)
    print("model | best alpha | CV R2 | test R2 | MAE | RMSE")
    for name, (m, gs) in models.items():
        cv_r2 = gs.best_score_ if gs else cross_val_score(m, X_tr, y_tr, cv=5, scoring="r2").mean()
        p = m.predict(X_te)
        alpha = gs.best_params_["model__alpha"] if gs else "-"
        print(f"{name} | {alpha} | {cv_r2:.4f} | {r2_score(y_te, p):.4f} | {mean_absolute_error(y_te, p):.2f} | "
              f"{mean_squared_error(y_te, p) ** 0.5:.2f}")
    lasso_coef = pd.Series(models["Lasso"][0].named_steps["model"].coef_, index=SPEND_X)
    print("Lasso coefficients:", lasso_coef.round(3).to_dict())
    print("Lasso zero coefficients:", list(lasso_coef[lasso_coef == 0].index))

    print("\n=== Stability of the hours_watched_per_week coefficient (5 x 80% subsamples)")
    j = SPEND_X.index("hours_watched_per_week")
    coefs = {"LinearRegression": [], "Ridge(alpha=30)": []}
    for k in range(5):
        Xs = X_tr.sample(frac=0.8, random_state=k)
        ys = y_tr.loc[Xs.index]
        coefs["LinearRegression"].append(mk(LinearRegression()).fit(Xs, ys).named_steps["model"].coef_[j])
        coefs["Ridge(alpha=30)"].append(mk(Ridge(alpha=30)).fit(Xs, ys).named_steps["model"].coef_[j])
    for name, c in coefs.items():
        print(f"{name}: coefs {np.round(c, 2)}, std ddof=0 {np.std(c):.3f}, ddof=1 {np.std(c, ddof=1):.3f}")
    return models["Ridge"][0]


def revenue_at_risk(subs, seg, ridge):
    """Combine Part B probabilities with predicted next recharge; write the top 15 to outputs/retention_priority.csv."""
    scores = pd.read_csv("outputs/test_scores.csv")
    df = scores.merge(subs[["subscriber_id"] + SPEND_X], on="subscriber_id").merge(seg[["subscriber_id", "segment_name"]], on="subscriber_id")
    df["predicted_next_recharge_inr"] = ridge.predict(df[SPEND_X]).round(2)
    df["revenue_at_risk_inr"] = (df["churn_probability"] * df["predicted_next_recharge_inr"]).round(2)
    top = df.sort_values("revenue_at_risk_inr", ascending=False).head(15)
    cols = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]
    top[cols].to_csv("outputs/retention_priority.csv", index=False)
    print("\n=== Revenue at risk: top 15 test subscribers\n" + top[cols].to_string(index=False))
    print(f"sum of revenue at risk: INR {top['revenue_at_risk_inr'].sum():,.2f}; actually churned: {int(top['churned'].sum())} of 15")
    assert top["churned"].sum() >= 9


def main():
    """Run every Part C task."""
    subs = pd.read_csv("data/clean/subscribers.csv")
    seg = segments(subs)
    ridge = spend_model(subs)
    revenue_at_risk(subs, seg, ridge)


if __name__ == "__main__":
    main()
