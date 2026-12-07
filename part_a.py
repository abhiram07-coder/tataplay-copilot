"""Part A -- audit the raw exports, clean them, store them in SQLite and run the SQL queries.

Run: python part_a.py   (needs data/raw/ from generate_data.py)
Writes data/clean/*.csv and data/tataplay.db. No missing value is filled here (imputation lives in the Part B pipeline).
"""
import os
import re
import shutil
import sqlite3

import pandas as pd

RAW, CLEAN, DB = os.path.join("data", "raw"), os.path.join("data", "clean"), os.path.join("data", "tataplay.db")
CITY_MAP = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai", "calcutta": "Kolkata",
            "new delhi": "Delhi", "hyd": "Hyderabad", "chennai": "Chennai", "mumbai": "Mumbai",
            "bengaluru": "Bengaluru", "delhi": "Delhi", "hyderabad": "Hyderabad", "pune": "Pune", "kolkata": "Kolkata"}
AUTO_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}


def audit_table(df, name):
    """Print shape, dtypes and missing-value count/percentage for every column of a raw table."""
    print(f"\n=== Audit: {name} shape={df.shape}")
    miss = df.isna().sum()
    out = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": miss, "missing_pct": (miss / len(df) * 100).round(2)})
    print(out.to_string())


def is_plain_number(v):
    """True if a raw text value is a plain (optionally decimal) number."""
    return bool(re.fullmatch(r"\s*-?\d+(\.\d+)?\s*", str(v)))


def audit(subs, rech):
    """Print the audit figures the brief asks for."""
    audit_table(subs, "subscribers.csv")
    audit_table(rech, "recharges.csv")
    age = pd.to_numeric(subs["age"], errors="coerce")
    print("\n=== Audit figures")
    print("subscribers rows:", len(subs))
    print("subscribers exact duplicate rows:", int(subs.duplicated().sum()))
    print("distinct subscriber_id:", subs["subscriber_id"].nunique())
    print("blank age:", int(subs["age"].isna().sum()))
    print("age outside 10-100:", int(((age < 10) | (age > 100)).sum()))
    print("blank payment_mode:", int(subs["payment_mode"].isna().sum()))
    print("distinct raw city spellings:", subs["city"].nunique())
    print("distinct raw auto_renew spellings:", subs["auto_renew"].nunique())
    print("blank next_cycle_recharge_inr:", int(subs["next_cycle_recharge_inr"].isna().sum()))
    print("recharges rows:", len(rech))
    print("recharges exact duplicate rows:", int(rech.duplicated().sum()))
    print("distinct recharge_id:", rech["recharge_id"].nunique())
    print("amount_inr not plain numbers:", int((~rech["amount_inr"].map(is_plain_number)).sum()))
    print("distinct raw status spellings:", rech["status"].nunique(), sorted(rech["status"].unique()))
    print("recharge rows with unknown subscriber_id:", int((~rech["subscriber_id"].isin(subs["subscriber_id"])).sum()))


def clean_subscribers(subs):
    """Deduplicate, standardise city and auto_renew, null impossible ages. Returns the clean frame."""
    print("\n=== Cleaning subscribers")
    n0 = len(subs)
    s = subs.drop_duplicates().copy()
    print(f"rule 1: drop exact duplicates -> removed {n0 - len(s)} rows, {len(s)} remain")
    raw_city = s["city"].copy()
    s["city"] = s["city"].str.strip().str.lower().map(CITY_MAP)
    assert s["city"].notna().all()
    print(f"rule 2: standardise city (trim, case, aliases) -> {int((raw_city != s['city']).sum())} values changed")
    raw_auto = s["auto_renew"].copy()
    s["auto_renew"] = s["auto_renew"].str.strip().str.lower().map(AUTO_MAP)
    assert s["auto_renew"].notna().all()
    print(f"rule 3: auto_renew -> Yes/No -> {int((raw_auto != s['auto_renew']).sum())} values changed")
    age = pd.to_numeric(s["age"], errors="coerce")
    bad = (age < 10) | (age > 100)
    s["age"] = age.mask(bad)
    print(f"rule 4: age outside 10-100 -> missing -> {int(bad.sum())} values changed")
    print("city counts:", s["city"].value_counts().to_dict())
    print("auto_renew counts:", s["auto_renew"].value_counts().to_dict())
    print("missing age:", int(s["age"].isna().sum()), "| missing payment_mode:", int(s["payment_mode"].isna().sum()))
    print(f"churned: {int(s['churned'].sum())} ({s['churned'].mean() * 100:.2f}%)")
    return s.reset_index(drop=True)


def clean_recharges(rech, subs):
    """Deduplicate, drop orphans, lower-case status, fix amounts, parse dates. Returns the clean frame."""
    print("\n=== Cleaning recharges")
    n0 = len(rech)
    r = rech.drop_duplicates().copy()
    print(f"rule 1: drop exact duplicates -> removed {n0 - len(r)} rows, {len(r)} remain")
    n1 = len(r)
    r = r[r["subscriber_id"].isin(subs["subscriber_id"])].copy()
    print(f"rule 2: drop rows with unknown subscriber -> removed {n1 - len(r)} rows, {len(r)} remain")
    raw_status = r["status"].copy()
    r["status"] = r["status"].str.strip().str.lower()
    print(f"rule 3: lower-case status -> {int((raw_status != r['status']).sum())} values changed")
    amt = pd.to_numeric(r["amount_inr"], errors="coerce")
    bad = amt.isna()
    monthly = r["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"])
    r["amount_inr"] = amt.fillna(monthly).astype(int)
    print(f"rule 4: non-numeric amount rebuilt from monthly_recharge_inr -> {int(bad.sum())} values rebuilt")
    r["recharge_date"] = pd.to_datetime(r["recharge_date"], format="%Y-%m-%d").dt.date
    print("rule 5: recharge_date parsed as a date (all rows)")
    print("status counts:", r["status"].value_counts().to_dict())
    print("total successful amount INR:", int(r.loc[r["status"] == "success", "amount_inr"].sum()))
    return r.reset_index(drop=True)


def load_queries(path=os.path.join("sql", "queries.sql")):
    """Split sql/queries.sql into {name: sql} using the '-- name:' markers."""
    text = open(path).read()
    parts = re.split(r"^-- name:\s*(\S+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def run_queries(con, subs, rech):
    """Run the four queries and print their results plus the pandas cross-check."""
    q = load_queries()
    pd.set_option("display.width", 200)
    print("\n=== Q1 revenue by plan")
    q1 = pd.read_sql(q["Q1_revenue_by_plan"], con)
    print(q1.to_string(index=False))
    plans = pd.read_csv(os.path.join(CLEAN, "plans.csv"))
    ok = rech[rech["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id").merge(plans, on="plan_id")
    g = ok.groupby("plan_name").agg(revenue=("amount_inr", "sum"), avg=("amount_inr", "mean"), subs=("subscriber_id", "nunique"))
    print("pandas check (Premium):", g.loc["Premium"].round(2).to_dict())

    print("\n=== Q2 never successfully recharged")
    q2 = pd.read_sql(q["Q2_never_recharged"], con)
    print("subscribers:", len(q2), "| with tenure_months = 0:", int((q2["tenure_months"] == 0).sum()))

    print("\n=== Q3 rank within city")
    q3 = pd.read_sql(q["Q3_rank_within_city"], con)
    print("RANK()=1 per city:", q3[q3["rnk"] == 1].groupby("city").size().to_dict())
    print("ROW_NUMBER()=1 per city:", q3[q3["row_num"] == 1].groupby("city").size().to_dict())
    print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

    print("\n=== Q4 running total for TP00010")
    print(pd.read_sql(q["Q4_running_total_TP00010"], con).to_string(index=False))


def main():
    """Audit, clean, store and query."""
    subs = pd.read_csv(os.path.join(RAW, "subscribers.csv"), dtype={"age": str})
    rech = pd.read_csv(os.path.join(RAW, "recharges.csv"), dtype={"amount_inr": str})
    audit(subs, rech)
    cs = clean_subscribers(subs)
    cr = clean_recharges(rech, cs)
    os.makedirs(CLEAN, exist_ok=True)
    cs.to_csv(os.path.join(CLEAN, "subscribers.csv"), index=False)
    cr.to_csv(os.path.join(CLEAN, "recharges.csv"), index=False)
    shutil.copy(os.path.join(RAW, "plans.csv"), os.path.join(CLEAN, "plans.csv"))
    if os.path.exists(DB):
        os.remove(DB)
    with sqlite3.connect(DB) as con:
        cs.to_sql("subscribers", con, index=False)
        cr.assign(recharge_date=cr["recharge_date"].astype(str)).to_sql("recharges", con, index=False)
        pd.read_csv(os.path.join(CLEAN, "plans.csv")).to_sql("plans", con, index=False)
        print("\nSQLite version:", sqlite3.sqlite_version)
        run_queries(con, cs, cr)


if __name__ == "__main__":
    main()
