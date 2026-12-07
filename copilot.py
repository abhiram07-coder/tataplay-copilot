"""copilot.py -- the Retention Copilot: one validated retention brief per priority subscriber.

Run: python copilot.py   (needs data/tataplay.db, outputs/churn_model.joblib, outputs/retention_priority.csv, outputs/segments.csv)
Writes outputs/retention_briefs.jsonl.
"""
import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError

import mock_llm
from features import FEATURES, build_features
from llm_client import call_llm
from rag import build_collection, format_context, retrieve

DB = os.path.join("data", "tataplay.db")
POLICY_FILES = set(os.listdir(os.path.join("data", "policies")))
SYSTEM = ("RETENTION BRIEF. You write retention briefs for the Tata Play retention desk. Reply with one JSON object only, "
          "with the keys subscriber_id, risk_band, recommended_action and policy_source. Use only the policy context below; "
          "policy_source must be the file name of the policy that supports the action.")
MAX_RETRIES = 2


class RetentionBrief(BaseModel):
    """The validated brief the model must return."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def risk_band(p):
    """High if p >= 0.40, Medium if p >= 0.20, else Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def read_subscriber(con, sid):
    """Read the subscriber row and its recharges from SQLite, build the Part B feature row, and SQL-count the facts."""
    subs = pd.read_sql("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=[sid])
    rech = pd.read_sql("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=[sid])
    row = build_features(subs.replace({None: np.nan}), rech)
    tenure, n_failed = con.execute(
        """SELECT s.tenure_months,
                  COALESCE(SUM(CASE WHEN r.status = 'failed' AND r.recharge_date <= '2026-03-31' THEN 1 END), 0)
           FROM subscribers s LEFT JOIN recharges r ON r.subscriber_id = s.subscriber_id
           WHERE s.subscriber_id = ? GROUP BY s.subscriber_id""", [sid]).fetchone()
    return row, int(tenure), int(n_failed)


def check(brief, sid, band):
    """Consistency checks beyond the schema."""
    problems = []
    if brief.subscriber_id != sid:
        problems.append(f"subscriber_id must be {sid}")
    if brief.risk_band != band:
        problems.append(f"risk_band must be {band}")
    if brief.policy_source not in POLICY_FILES:
        problems.append(f"policy_source must be one of {sorted(POLICY_FILES)}")
    if problems:
        raise ValueError("; ".join(problems))


def build_brief(subscriber_id, con, model, priority, segments, col):
    """Gather facts, re-score, retrieve policy, call the model and validate. Returns one JSON-serialisable dict."""
    row, tenure, n_failed = read_subscriber(con, subscriber_id)
    p_file = float(priority.loc[subscriber_id, "churn_probability"])
    p_model = float(model.predict_proba(row[FEATURES])[0, 1])
    assert round(p_file, 4) == round(p_model, 4), (subscriber_id, p_file, p_model)
    band = risk_band(p_file)
    segment = segments.loc[subscriber_id, "segment_name"]
    hits = retrieve(col, f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges")
    facts = {"subscriber_id": subscriber_id, "risk_band": band, "tenure_months": tenure, "failed_recharges_6m": n_failed,
             "segment": segment, "churn_probability": round(p_file, 4)}
    user = (f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {tenure}\n"
            f"failed_recharges_6m: {n_failed}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{format_context(hits)}")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    brief, status, attempts = None, "manual_review", 0
    for attempts in range(1, MAX_RETRIES + 2):
        reply = call_llm(messages)
        try:
            brief = RetentionBrief.model_validate_json(reply)
            check(brief, subscriber_id, band)
            status = "valid"
            break
        except (ValidationError, ValueError) as e:
            brief = None
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
    return {"facts": facts, "retrieved_sources": [h["source"] for h in hits], "status": status, "attempts": attempts,
            "brief": brief.model_dump() if brief else None}


def expected_action(band, tenure, n_failed):
    """The rule verifiable from retention_offers_policy.txt."""
    if band != "High":
        return "No retention offer applies; keep monitoring the account."
    if n_failed >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."
    if tenure >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."
    return "Offer a free add-on pack for 2 months."


def main():
    """Build briefs for the 15 priority subscribers and report the counts."""
    priority = pd.read_csv("outputs/retention_priority.csv").set_index("subscriber_id")
    segments = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")
    model = joblib.load("outputs/churn_model.joblib")
    col = build_collection(400, 60, name="copilot_policies")
    mock_llm.reset()
    out = []
    with sqlite3.connect(DB) as con, open("outputs/retention_briefs.jsonl", "w") as f:
        for sid in priority.index:
            rec = build_brief(sid, con, model, priority, segments, col)
            out.append(rec)
            f.write(json.dumps(rec) + "\n")
    df = pd.DataFrame([{**r["facts"], "status": r["status"], **(r["brief"] or {})} for r in out])
    df["rule_action"] = [expected_action(b, t, n) for b, t, n in zip(df.risk_band, df.tenure_months, df.failed_recharges_6m)]
    print("valid briefs:", int((df.status == "valid").sum()), "/", len(df))
    print("per risk band:", df.risk_band.value_counts().to_dict())
    print("per action:", df.recommended_action.value_counts().to_dict())
    print("policy sources:", df.policy_source.value_counts().to_dict())
    print("all briefs follow the rule:", bool((df.recommended_action == df.rule_action).all()))
    print(df[["subscriber_id", "churn_probability", "risk_band", "tenure_months", "failed_recharges_6m", "segment",
              "recommended_action"]].to_string(index=False))


if __name__ == "__main__":
    main()
