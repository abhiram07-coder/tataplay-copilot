"""Part D task 3 -- validated structured extraction with retry and graceful failure. Run: python part_d3_extract.py"""
import json
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import STATS, call_llm, lc_messages_to_dicts, reset_stats

MAX_RETRIES = 2


class TicketRecord(BaseModel):
    """Structured fields extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def pydantic_demo():
    """Show coercion and the two validation errors on hand-made inputs."""
    print("=== Pydantic behaviour")
    r = TicketRecord(subscriber_id=None, category="billing", urgency="3", wants_refund=False)
    print(f'urgency="3" -> {r.urgency!r} ({type(r.urgency).__name__})')
    for bad in [{"urgency": 9}, {"category": "refund"}]:
        data = {"subscriber_id": None, "category": "billing", "urgency": 3, "wants_refund": False, **bad}
        try:
            TicketRecord(**data)
        except ValidationError as e:
            err = e.errors()[0]
            print(f"{bad} -> ValidationError: field={err['loc'][0]}, type={err['type']}")


parser = PydanticOutputParser(pydantic_object=TicketRecord)
prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. You extract structured fields from customer support tickets of a satellite TV provider. "
               "Return only a JSON object, with no extra text.\n{format_instructions}"),
    ("human", "{ticket}"),
]).partial(format_instructions=parser.get_format_instructions())
_last = {}


def _llm(prompt_value):
    """LLM step for the chain; remembers the messages and the raw reply so a retry can show them to the model."""
    _last["messages"] = lc_messages_to_dicts(prompt_value)
    _last["reply"] = call_llm(_last["messages"])
    return _last["reply"]


chain = prompt | _llm | parser


def failure_kind(reply):
    """'invalid_json' if the reply is not JSON at all, otherwise 'schema' (valid JSON that breaks the model)."""
    try:
        json.loads(reply)
        return "schema"
    except ValueError:
        return "invalid_json"


def extract(ticket):
    """Run the chain with up to 2 corrective retries.

    Returns (status, attempts, record or None, first_failure_kind or None, first raw reply)."""
    try:
        return "valid", 1, chain.invoke({"ticket": ticket}), None, _last["reply"]
    except OutputParserException as e:
        first, err, first_reply = failure_kind(_last["reply"]), e, _last["reply"]
    messages = list(_last["messages"])
    reply = _last["reply"]
    for attempt in range(2, MAX_RETRIES + 2):
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"VALIDATION ERROR: {err}"}]
        reply = call_llm(messages)
        try:
            return "valid", attempt, parser.parse(reply), first, first_reply
        except OutputParserException as e:
            err = e
    return "manual_review", MAX_RETRIES + 1, None, first, first_reply


def main():
    """Process all 150 tickets in file order and write outputs/ticket_extractions.jsonl."""
    pydantic_demo()
    t = pd.read_csv("data/raw/tickets.csv")
    mock_llm.reset()
    reset_stats()
    rows, kinds = [], []
    with open("outputs/ticket_extractions.jsonl", "w") as f:
        for tid, text in zip(t["ticket_id"], t["text"]):
            status, attempts, rec, kind, first_reply = extract(text)
            if kind:
                kinds.append((kind, first_reply, text))
            rows.append({"ticket_id": tid, "status": status, "attempts": attempts, "record": rec})
            f.write(json.dumps({"ticket_id": tid, "status": status, "attempts": attempts,
                                "record": json.loads(rec.model_dump_json()) if rec else None}) + "\n")
    df = pd.DataFrame(rows)
    print("\n=== Extraction outcomes")
    print("valid on first attempt:", int(((df.status == "valid") & (df.attempts == 1)).sum()))
    print("valid after one retry:", int(((df.status == "valid") & (df.attempts == 2)).sum()))
    print("valid after two retries:", int(((df.status == "valid") & (df.attempts == 3)).sum()))
    print("manual_review:", int((df.status == "manual_review").sum()), list(df.loc[df.status == "manual_review", "ticket_id"]))
    k = pd.Series([x[0] for x in kinds]).value_counts().to_dict()
    unreadable = sum(1 for x in kinds if x[2].strip() == "...")
    print(f"first-attempt failures: {len(kinds)} -> {k} (of the invalid_json, {unreadable} are unreadable '...' tickets)")
    schema = [json.loads(x[1]) for x in kinds if x[0] == "schema"]
    prose = sum(1 for x in kinds if x[0] == "invalid_json" and x[2].strip() != "...")
    print(f"  invalid_json: {prose} chatty prose + {unreadable} unreadable; schema: "
          f"{sum(not 1 <= d['urgency'] <= 5 for d in schema)} urgency out of range, "
          f"{sum(d['category'] not in ('billing', 'signal', 'plan_change', 'cancellation', 'other') for d in schema)} bad category")
    print("  example prose reply:", next(x[1] for x in kinds if x[0] == "invalid_json" and x[2].strip() != "...")[:90])
    recs = [r for r in df.record if r is not None]
    print("rate-limited responses recovered:", STATS["rate_limited"])
    print("valid records:", len(recs), "| wants_refund true:", sum(r.wants_refund for r in recs),
          "| null subscriber_id:", sum(r.subscriber_id is None for r in recs))


if __name__ == "__main__":
    main()
