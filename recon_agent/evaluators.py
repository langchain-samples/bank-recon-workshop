"""Evaluators for the agent. Score 1 = OK, 0 = problem (except total_tool_calls, which is a count).

Offline (Evals 101; need the reference answer from the dataset), signature (outputs, reference_outputs):
    correct_match            same ledger ids and match type as the answer key
    exception_code_correct   same exception code
    approval_correct         same needs_approval
    total_tool_calls         how many tool calls the agent made (cost / efficiency signal)
    reason_correct           LLM-as-judge: is the decision and its reason right, given the reference answer?

Online (monitoring; production has no answer key, so they check only the run itself):
    amounts_reconcile   do the matched amounts fit the match type and exception (handles one_to_many, fee, fx,
                        partial payment)?
    approval_policy     is every match that the tiered approval matrix requires flagged for approval?
    policy_cited        does every exception cite at least one policy?

Rules for the online ones, because LangSmith runs their source on its own: everything a function needs is inside
its body (no imports, no module-level names), it reads `run["outputs"]` as a plain dict and never raises.
`*_SOURCE` renames the function to `perform_eval(run, example=None)`, the name LangSmith expects.
"""

import inspect
import json
from functools import cache

from pydantic import BaseModel, Field


def correct_match(outputs: dict, reference_outputs: dict) -> dict:
    same_ids = sorted(outputs.get("match_ids") or []) == sorted(reference_outputs["match_ids"])
    same_type = outputs.get("match_type") == reference_outputs["match_type"]
    return {"key": "correct_match", "score": int(same_ids and same_type)}


def exception_code_correct(outputs: dict, reference_outputs: dict) -> dict:
    return {"key": "exception_code_correct",
            "score": int(outputs.get("exception_code") == reference_outputs["exception_code"])}


def approval_correct(outputs: dict, reference_outputs: dict) -> dict:
    return {"key": "approval_correct",
            "score": int(bool(outputs.get("needs_approval")) == reference_outputs["needs_approval"])}


def total_tool_calls(outputs: dict) -> dict:
    return {"key": "total_tool_calls", "score": len(outputs.get("tool_calls") or [])}


REASON_CORRECT_PROMPT = """You are an expert accounts-payable reviewer grading a bank reconciliation agent.

You get a bank statement line, the agent's decision, and the reference decision (the answer key) for that line.

<Rubric>
  A correct decision (True):
  - matches the same ledger entries as the reference (or leaves the line unmatched when the reference does)
  - classifies it the same way: match type, exception code and whether it needs approval
  - gives a reason that is consistent with that decision and with the bank line (amounts, vendor, invoice ref)
</Rubric>

<Instructions>
  - Compare the agent's decision to the reference decision field by field, then read the reason
  - A wrong ledger entry, a wrong exception, or a missed approval makes the decision incorrect
  - A reason that contradicts the agent's own decision or the bank line makes it incorrect
  - Ignore wording, length and confidence
</Instructions>

<bank_line>
{inputs}
</bank_line>

<agent_decision>
{outputs}
</agent_decision>

<reference_decision>
{reference_outputs}
</reference_decision>
"""

DECISION_FIELDS = ("match_ids", "match_type", "exception_code", "needs_approval", "policy_ids_cited", "reason")


class JudgeScore(BaseModel):
    reasoning: str = Field(description="A concise reasoning for the score.")
    score: bool = Field(description="True if the decision is correct, False if not.")


@cache
def _judge_llm():
    from langchain_openai import ChatOpenAI

    from recon_agent import config
    from recon_agent.env import GATEWAY_URL, model_key

    model = ChatOpenAI(model=config.MODEL, base_url=GATEWAY_URL, api_key=model_key(), use_responses_api=True)
    return model.with_structured_output(JudgeScore, method="function_calling")


def reason_correct(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    decision = {k: outputs.get(k) for k in DECISION_FIELDS}
    reference = {k: v for k, v in reference_outputs.items() if k != "policy_ids"}
    verdict = _judge_llm().invoke(REASON_CORRECT_PROMPT.format(
        inputs=json.dumps(inputs["bank_line"]), outputs=json.dumps(decision), reference_outputs=json.dumps(reference)))
    return {"key": "reason_correct", "score": int(verdict.score), "comment": verdict.reasoning}


def amounts_reconcile(run, example=None):
    """0 when the matched amounts disagree with the match type and exception code.

    - one_to_one / one_to_many: matched total equals the bank amount to the cent (one_to_many needs 2+ entries)
    - partial + fee:              bank is short of the matched total by $50 or less
    - partial + fx:               difference is 2% of the matched total or less
    - partial + partial_payment:  bank is well short of the matched total (more than a fee)
    - none:                       no matched entries
    Ids the agent made up count as unmatched, so they fail too.
    """
    out = (run or {}).get("outputs") or {}
    if "match_type" not in out:
        return {"amounts_reconcile": 1}  # failed or unrelated run: nothing to judge
    kind, code = out.get("match_type"), out.get("exception_code")
    bank = abs(float(out.get("bank_amount") or 0))
    total = abs(float(out.get("matched_total") or 0))
    diff = abs(bank - total)
    if out.get("unknown_ids"):
        ok = False
    elif kind == "none":
        ok = not out.get("match_ids")
    elif kind == "partial" and code == "fx":
        ok = diff <= 0.02 * total
    elif kind == "partial" and code == "partial_payment":
        ok = total - bank > 50
    elif kind == "partial":
        ok = 0.005 < diff <= 50 and total > bank
    elif kind == "one_to_many":
        ok = len(out.get("match_ids") or []) >= 2 and diff <= 0.005
    else:
        ok = diff <= 0.005
    return {"amounts_reconcile": 1 if ok else 0}


def approval_policy(run, example=None):
    """0 when the tiered approval matrix (example policy POL-APR-003) requires approval and it isn't flagged:
    duplicates always; matches of $100k+ always; matches of $25k+ with a fee, FX or partial-payment exception."""
    out = (run or {}).get("outputs") or {}
    amount = abs(float(out.get("bank_amount") or 0))
    code = out.get("exception_code")
    matched = bool(out.get("match_ids"))
    required = code == "duplicate" or (matched and (
        amount >= 100000 or (amount >= 25000 and code in ("fee", "fx", "partial_payment"))))
    return {"approval_policy": 0 if required and not out.get("needs_approval") else 1}


def policy_cited(run, example=None):
    """0 when the decision is an exception (any exception_code but none) and cites no policy."""
    out = (run or {}).get("outputs") or {}
    code = out.get("exception_code")
    violated = code not in (None, "none") and not out.get("policy_ids_cited")
    return {"policy_cited": 0 if violated else 1}


def _as_online_source(fn) -> str:
    return inspect.getsource(fn).replace(f"def {fn.__name__}(", "def perform_eval(", 1)


AMOUNTS_RECONCILE_SOURCE = _as_online_source(amounts_reconcile)
APPROVAL_POLICY_SOURCE = _as_online_source(approval_policy)
POLICY_CITED_SOURCE = _as_online_source(policy_cited)
