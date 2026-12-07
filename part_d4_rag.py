"""Part D task 4 -- retrieval-augmented policy assistant. Run: python part_d4_rag.py
(First run downloads all-MiniLM-L6-v2 once; set EMBEDDING_BACKEND=onnx to use Chroma's ONNX build instead of PyTorch.)"""
import json
import re

import pandas as pd

import mock_llm
from rag import FALLBACK, answer, answer_ungrounded, build_collection, chunk_text, load_policies, retrieve


def norm(s):
    """Collapse whitespace so a fact split by stray line breaks is still found."""
    return re.sub(r"\s+", " ", s or "")


def keyword_baseline(question, policies):
    """File sharing the most non-stop words with the question (ties -> alphabetically first)."""
    q = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    scores = {f: len(q & (set(re.findall(r"[a-z]+", t.lower())) - mock_llm.STOP)) for f, t in sorted(policies.items())}
    return max(sorted(scores), key=lambda f: scores[f])


def main():
    """Chunk, embed, evaluate retrieval, calibrate a threshold, answer all questions, compare chunk sizes."""
    policies = load_policies()
    print("=== Chunks (400/60)")
    counts = {f: len(chunk_text(t)) for f, t in policies.items()}
    print(counts, "total", sum(counts.values()))

    col = build_collection(400, 60)
    ev = pd.read_csv("data/raw/policy_eval.csv").fillna("")
    ev["answerable"] = ev["expected_file"] != ""
    hits = [retrieve(col, q) for q in ev["question"]]
    ev["top1_source"] = [h[0]["source"] for h in hits]
    ev["top1_similarity"] = [round(h[0]["similarity"], 4) for h in hits]
    ev["hit_at_3"] = [e in [x["source"] for x in h] if e else False for e, h in zip(ev["expected_file"], hits)]
    ev["keyword_top1"] = [keyword_baseline(q, policies) for q in ev["question"]]
    a, u = ev[ev.answerable], ev[~ev.answerable]
    print("\n=== Retrieval evaluation")
    print(f"answerable: top-3 file hits {int(a.hit_at_3.sum())}/12, top-1 file correct {int((a.top1_source == a.expected_file).sum())}/12")
    print(f"answerable top-1 similarity: {a.top1_similarity.min():.3f} to {a.top1_similarity.max():.3f} (mean {a.top1_similarity.mean():.3f})")
    print("unanswerable top-1 similarity:", list(u.top1_similarity.round(3)))
    print(f"keyword baseline top-1 correct: {int((a.keyword_top1 == a.expected_file).sum())}/12")
    print(ev[["question", "expected_file", "top1_source", "top1_similarity", "keyword_top1"]].to_string(index=False))

    lo, hi = a.top1_similarity.min(), u.top1_similarity.max()
    threshold = round((lo + hi) / 2, 3)
    print(f"\n=== Threshold: lowest answerable {lo:.3f}, highest unanswerable {hi:.3f} -> threshold {threshold:.3f} "
          f"(window {lo - hi:.3f})")

    mock_llm.reset()
    ev["grounded_answer"] = [answer(col, q, threshold)[0] for q in ev["question"]]
    mock_llm.reset()
    ev["ungrounded_answer"] = [answer_ungrounded(q) for q in ev["question"]]
    a, u = ev[ev.answerable], ev[~ev.answerable]
    print("400/60 expected fact in top-3 chunks:",
          sum(f in norm(" ".join(x["text"] for x in h)) for f, h, ok in zip(ev.expected_fact, hits, ev.answerable) if ok), "/ 12")
    print("grounded answers containing the expected fact:",
          sum(f in norm(g) for f, g in zip(a.expected_fact, a.grounded_answer)), "/ 12")
    print("unanswerable questions given the fallback:", int((u.grounded_answer == FALLBACK).sum()), "/ 4")
    print("distinct ungrounded answers:", ev.ungrounded_answer.nunique(), "->", ev.ungrounded_answer.iloc[0])
    for q, g in zip(ev.question, ev.grounded_answer):
        print(f"  Q: {q}\n     A: {norm(g)[:160]}")
    ev[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer", "ungrounded_answer"]] \
        .to_csv("outputs/rag_eval.csv", index=False)

    print("\n=== Chunk size 200/30 (12 answerable questions)")
    small = build_collection(200, 30)
    print("chunks:", small.count())
    fact_in_top3 = ans_ok = ans_ok_thr = 0
    mock_llm.reset()
    for q, f in zip(a.question, a.expected_fact):
        hs = retrieve(small, q)
        fact_in_top3 += f in norm(" ".join(h["text"] for h in hs))
        ans_ok += f in norm(answer(small, q, threshold=-1.0)[0])
    mock_llm.reset()
    for q, f in zip(a.question, a.expected_fact):
        ans_ok_thr += f in norm(answer(small, q, threshold)[0])
    print(f"expected fact in top-3 chunks: {fact_in_top3}/12; grounded answers containing it: {ans_ok}/12 "
          f"(with the 400/60 rejection threshold applied as well: {ans_ok_thr}/12)")
    json.dump({"threshold": threshold}, open("outputs/rag_meta.json", "w"))


if __name__ == "__main__":
    main()
