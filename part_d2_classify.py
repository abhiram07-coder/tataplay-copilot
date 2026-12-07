"""Part D task 2 -- prompt design and few-shot ticket classification. Run: python part_d2_classify.py"""
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from llm_client import STATS, llm_runnable, reset_stats

LABELS = ["billing", "signal", "plan_change", "cancellation"]
WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-ticket classifier for a satellite TV and broadband provider. "
          "Read the customer ticket and assign exactly one of these four labels: billing, signal, plan_change, cancellation. "
          "Respond with only the label, in lower case, and nothing else. Do not create new labels.")


def few_shot_prompt():
    """The strong prompt plus the 13 labelled examples in the 'Ticket: ... / Label: ...' format."""
    ex = pd.read_csv("data/raw/few_shot_examples.csv")
    lines = "\n\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(ex["text"], ex["label"]))
    return STRONG + "\n\nExamples:\n\n" + lines


def make_chain(system_text):
    """prompt | llm function | StrOutputParser for a given system message."""
    prompt = ChatPromptTemplate.from_messages([("system", system_text.replace("{", "{{").replace("}", "}}")), ("human", "{ticket}")])
    return prompt | llm_runnable | StrOutputParser()


def main():
    """Run the three prompts over the 146 readable tickets and report validity and accuracy."""
    t = pd.read_csv("data/raw/tickets.csv")
    t = t[t["text"].str.strip() != "..."].reset_index(drop=True)
    print("readable tickets:", len(t))
    results = {}
    for name, sys_text in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", few_shot_prompt())]:
        mock_llm.reset()
        reset_stats()
        chain = make_chain(sys_text)
        out = [chain.invoke({"ticket": x}).strip() for x in t["text"]]
        valid = sum(o in LABELS for o in out)
        correct = sum(o == y for o, y in zip(out, t["true_category"]))
        results[name] = out
        print(f"{name}: valid {valid}/{len(t)}, correct {correct} ({correct / len(t) * 100:.2f}%), "
              f"rate limits recovered {STATS['rate_limited']}  | example output: {out[0]!r}")
    t["zero_shot"], t["few_shot"] = results["zero_shot"], results["few_shot"]
    t[["ticket_id", "true_category", "zero_shot", "few_shot"]].to_csv("outputs/ticket_classification.csv", index=False)
    wrong = t[t["few_shot"] != t["true_category"]]
    print("\nfew-shot errors:")
    for _, r in wrong.iterrows():
        print(f"  {r.ticket_id} true={r.true_category} pred={r.few_shot}: {r.text}")


if __name__ == "__main__":
    main()
