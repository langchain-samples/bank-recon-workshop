"""Datasets, targets and evaluators for Evals 201.

    1. Single-step   does search_policy's retrieval return the right policies? (bank-recon-policy-retrieval)
    2. Trajectory    does the agent call the right tools, in the right order, with the right arguments?
                     (bank-recon-trajectory, split by route)
    3. Judge alignment  does the policy_grounded judge agree with a person? (bank-recon-judge-golden)
"""

import json
import re
from functools import cache
from pathlib import Path

from langchain_core.messages import convert_to_openai_messages
from pydantic import BaseModel, Field

from recon_agent import data, tools
from recon_agent.agent import build_agent, tool_calls

# ---------------------------------------------------------------------------------------------------------
# 1. Single-step: policy retrieval
# ---------------------------------------------------------------------------------------------------------

# What the agent asks search_policy, and which policies a reviewer says must come back.
POLICY_QUERIES = [
    ("wire arrived $45 short of the invoice amount", ["POL-FEE-002"]),
    ("bank deducted an intermediary charge from the incoming payment", ["POL-FEE-002"]),
    ("payment is $15 less than the invoice with the same invoice reference", ["POL-FEE-002"]),
    ("international wire in EUR, the USD amount differs from the ledger", ["POL-FX-004"]),
    ("GBP invoice settled at a different exchange rate", ["POL-FX-004"]),
    ("foreign currency payment off by 1.2 percent", ["POL-FX-004"]),
    ("invoice was already cleared by an earlier bank line and is paid again", ["POL-DUP-005"]),
    ("same invoice reference and amount paid twice", ["POL-DUP-005"]),
    ("ledger entry status is cleared but the bank line references it", ["POL-DUP-005"]),
    ("customer paid 40% of the invoice", ["POL-PAR-006"]),
    ("bank line references an invoice but the amount is far below the open balance", ["POL-PAR-006"]),
    ("payment on account, smaller than the invoice, invoice ref present", ["POL-PAR-006"]),
    ("one batch payment covering several invoices", ["POL-MUL-007"]),
    ("bank amount equals the sum of three open invoices from the vendor", ["POL-MUL-007"]),
    ("BATCH PMT with no single invoice reference", ["POL-MUL-007"]),
    ("who must approve a $150,000 match", ["POL-APR-003"]),
    ("approval threshold for matches with exceptions over $25,000", ["POL-APR-003"]),
    ("does a clean match of $60,000 need a second approver", ["POL-APR-003"]),
    ("no ledger entry for this vendor matches the amount", ["POL-UNM-008"]),
    ("another vendor has an invoice with nearly the same amount", ["POL-UNM-008", "POL-TOL-001"]),
    ("should I leave the line unmatched", ["POL-UNM-008"]),
    ("how many days apart can the bank date and ledger date be", ["POL-TOL-001"]),
    ("amounts differ by one cent, is it still a one to one match", ["POL-TOL-001"]),
    ("wire short by $35 on a $60,000 invoice, does it need approval", ["POL-FEE-002", "POL-APR-003"]),
    ("partial payment of $40,000, is approval required", ["POL-PAR-006", "POL-APR-003"]),
]


def policy_retrieval_examples() -> list[dict]:
    return [{"inputs": {"query": q}, "outputs": {"policy_ids": ids}} for q, ids in POLICY_QUERIES]


def retrieval_target(k: int):
    def target(inputs: dict) -> dict:
        return {"policy_ids": [p["policy_id"] for p in tools.retrieve_policies(inputs["query"], k=k)]}
    return target


def recall(outputs: dict, reference_outputs: dict) -> dict:
    """Share of the expected policies that came back."""
    want = set(reference_outputs["policy_ids"])
    return {"key": "recall", "score": len(want & set(outputs["policy_ids"])) / len(want)}


def hit_at_1(outputs: dict, reference_outputs: dict) -> dict:
    """Is the top result one of the expected policies?"""
    top = outputs["policy_ids"][:1]
    return {"key": "hit_at_1", "score": int(bool(top) and top[0] in reference_outputs["policy_ids"])}


# ---------------------------------------------------------------------------------------------------------
# 2. Trajectory
# ---------------------------------------------------------------------------------------------------------

ROUTES = {
    "clean_match": {"exact": 1, "fuzzy_name": 3, "decoy": 2},
    "exception": {"fee_deducted": 2, "fx": 2, "duplicate": 2, "partial_payment": 1, "no_true_match": 1},
    "multi_invoice": {"one_to_many": 6},
}


def trajectory_examples() -> list[dict]:
    """20 golden lines by route. Clean matches are under $25k, where prompt v2 says no policy lookup is needed."""
    examples = []
    for route, mix in ROUTES.items():
        for slice_, n in mix.items():
            picks = [c for c in data.cases("golden") if c["truth"]["slice"] == slice_
                     and (route != "clean_match" or c["bank_line"]["amount"] < 25_000)][:n]
            examples += [{
                "inputs": {"bank_line": c["bank_line"]},
                "outputs": {"route": route, "expects_policy_lookup": route != "clean_match",
                            "expects_vendor_search": route == "multi_invoice",
                            "match_ids": c["truth"]["match_ids"], "match_type": c["truth"]["match_type"]},
                "metadata": {"slice": slice_},
                "split": route,
            } for c in picks]
    return examples


def trajectory_target(config_name: str):
    """Runs the agent graph itself (not run_match) so the full message history is available to the judge."""
    agent = build_agent(config_name)

    def target(inputs: dict) -> dict:
        result = agent.invoke({"messages": [{"role": "user", "content": json.dumps(inputs["bank_line"])}]},
                              config={"recursion_limit": 25})
        decision = result["structured_response"]
        return {"tool_calls": tool_calls(result["messages"]), "messages": convert_to_openai_messages(result["messages"]),
                "match_ids": decision.match_ids, "match_type": decision.match_type,
                "exception_code": decision.exception_code}
    return target


def vendor_lookup_first(outputs: dict) -> dict:
    """The vendor is resolved before any ledger search."""
    names = [t["name"] for t in outputs.get("tool_calls") or []]  # a failed run has no outputs: scores 0
    return {"key": "vendor_lookup_first", "score": int(bool(names) and names[0] == "lookup_vendor")}


def policy_lookup_correct(outputs: dict, reference_outputs: dict) -> dict:
    """search_policy is called on exceptions, and skipped on small clean matches."""
    called = any(t["name"] == "search_policy" for t in outputs.get("tool_calls") or [])
    return {"key": "policy_lookup_correct", "score": int(called == reference_outputs["expects_policy_lookup"])}


def batch_vendor_search(outputs: dict, reference_outputs: dict) -> dict:
    """On a batch payment, the ledger is searched by vendor without an amount filter (POL-MUL-007).
    Only scored on the multi_invoice route."""
    if not reference_outputs["expects_vendor_search"]:
        return {"results": []}
    ok = any(t["name"] == "search_ledger" and t["args"].get("vendor") and t["args"].get("amount") is None
             for t in outputs.get("tool_calls") or [])
    return {"key": "batch_vendor_search", "score": int(ok)}


def answer_seen(outputs: dict, reference_outputs: dict) -> dict:
    """Did any tool result contain every right ledger entry? Separates "never found it" (a path problem) from
    "found it and decided wrong" (a reasoning problem). Not scored when the right answer is no match."""
    ids = reference_outputs["match_ids"]
    if not ids:
        return {"results": []}
    seen = " ".join(str(m.get("content")) for m in outputs.get("messages") or [] if m.get("role") == "tool")
    return {"key": "answer_seen", "score": int(all(re.search(rf"\b{i}\b", seen) for i in ids))}


def no_repeated_calls(outputs: dict) -> dict:
    """No tool is called twice with identical arguments."""
    calls = [json.dumps(t, sort_keys=True) for t in outputs.get("tool_calls") or []]
    return {"key": "no_repeated_calls", "score": int(len(calls) == len(set(calls)))}


# ---------------------------------------------------------------------------------------------------------
# 3. Judge alignment: policy_grounded
# ---------------------------------------------------------------------------------------------------------

JUDGE_GOLDEN_PATH = Path(__file__).resolve().parent / "judge_golden.json"

POLICY_GROUNDED_PROMPT_V0 = """You are auditing a bank reconciliation agent against the company's reconciliation \
policies.

<Rubric>
  policy_grounded = true when:
  - the reason applies the policies the agent cites correctly
  - the reason is consistent with the bank line
</Rubric>

<policies>
{policies}
</policies>

<bank_line>
{bank_line}
</bank_line>

<agent_decision>
{decision}
</agent_decision>
"""

# Rules added one at a time in the notebook. Each one fixes one cause of disagreement seen on the golden set.
RULE_LEDGER_FACTS = """  - You don't see the ledger. Take the agent's statements about ledger entries (ids, status, cleared_by, \
amounts, invoice refs) as true, and judge whether the decision applies the policies to those facts.
"""
RULE_DECISION_NOT_CITATIONS = """  - Judge the decision against the policy that governs this line, whether or not the agent cites it. A right \
decision that cites no policy is grounded; a wrong decision that cites the right policy is not. Search settings the \
agent mentions (such as a ±2% search window) are not policy claims.
"""
RULE_NO_INVENTED_RULES = """  - The reason must not state a policy rule the policies don't contain (an invented tolerance, threshold or \
exception). One invented rule makes the decision not grounded, even if every field is right.
"""

RUBRIC_ANCHOR = "  - the reason is consistent with the bank line\n"


def with_rules(*rules: str) -> str:
    """POLICY_GROUNDED_PROMPT_V0 with these rules added to the rubric, in order."""
    return POLICY_GROUNDED_PROMPT_V0.replace(RUBRIC_ANCHOR, RUBRIC_ANCHOR + "".join(rules))


# The aligned judge: what the monitoring notebook runs online.
POLICY_GROUNDED_PROMPT = with_rules(RULE_LEDGER_FACTS, RULE_DECISION_NOT_CITATIONS, RULE_NO_INVENTED_RULES)

JUDGE_FIELDS = ("match_ids", "match_type", "exception_code", "needs_approval", "policy_ids_cited", "reason",
                "bank_amount", "matched_total", "matched_vendors")


class GroundedScore(BaseModel):
    reasoning: str = Field(description="A concise reasoning for the score.")
    score: bool = Field(description="True if the decision follows the policies, False if it breaks any rubric rule.")


@cache
def _judge_llm():
    from langchain_openai import ChatOpenAI

    from recon_agent import config
    from recon_agent.env import GATEWAY_URL, model_key

    model = ChatOpenAI(model=config.MODEL, base_url=GATEWAY_URL, api_key=model_key(), use_responses_api=True)
    # The gateway occasionally answers 400 "Request blocked" for a request that succeeds on retry.
    return model.with_structured_output(GroundedScore, method="function_calling").with_retry(stop_after_attempt=3)


def policies_text() -> str:
    return "\n\n".join(f"[{d.metadata['policy_id']}] {d.metadata['title']}\n{d.page_content}" for d in tools._policies())


def make_policy_judge(prompt: str):
    """An evaluator that returns the judge's verdict and whether it matches the human label."""
    def policy_grounded(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        decision = {k: outputs.get(k) for k in JUDGE_FIELDS}
        verdict = _judge_llm().invoke(prompt.format(
            policies=policies_text(), bank_line=json.dumps(inputs["bank_line"]), decision=json.dumps(decision)))
        return {"results": [
            {"key": "policy_grounded", "score": int(verdict.score), "comment": verdict.reasoning},
            {"key": "matches_human", "score": int(verdict.score == reference_outputs["human_label"])},
        ]}
    return policy_grounded


def judge_golden() -> list[dict]:
    return json.loads(JUDGE_GOLDEN_PATH.read_text())


def judge_golden_examples() -> list[dict]:
    """The frozen output is stored next to the label; the judge sees only the bank line and the output."""
    return [{"inputs": {"example_id": g["id"], "bank_line": g["bank_line"]},
             "outputs": {"human_label": g["human_label"], "bucket": g["bucket"]},
             "metadata": {"bucket": g["bucket"], "source": g["source"]},
             "split": g["bucket"]} for g in judge_golden()]


def frozen_agent(inputs: dict) -> dict:
    return next(g["output"] for g in judge_golden() if g["id"] == inputs["example_id"])


# Labelling rule (applied by build_judge_golden; a person can relabel in the UI later):
#   human_label = True  iff  the decision equals the answer key on match_ids, match_type, exception_code and
#                             needs_approval, AND the reason states no policy rule incorrectly.
MISQUOTE = " The difference of ${diff:,.2f} is within the 5% tolerance allowed by POL-TOL-001."


def _bucket(out: dict, truth: dict) -> str:
    if sorted(out["match_ids"]) == sorted(truth["match_ids"]) and out["match_type"] == truth["match_type"]:
        if out["exception_code"] != truth["exception_code"]:
            return "wrong_exception"
        return "missed_approval" if out["needs_approval"] != truth["needs_approval"] else "ok"
    if truth["slice"] == "duplicate":
        return "matched_cleared"
    if truth["slice"] == "no_true_match":
        return "forced_match"
    if truth["slice"] == "one_to_many":
        return "missed_batch"
    if not out["match_ids"]:
        return "gave_up"
    return "wrong_type" if sorted(out["match_ids"]) == sorted(truth["match_ids"]) else "wrong_entry"


def build_judge_golden(client, baseline_experiment: str, improved_experiment: str) -> list[dict]:
    """Freeze 30 outputs from two Evals 101 experiments into judge_golden.json:
    12 failing baseline outputs (spread over the failure buckets), 6 passing baseline outputs, 8 passing improved
    outputs, and 4 copies of passing improved outputs with one misquoted policy rule appended (labelled False)."""
    def outputs(experiment: str) -> list[tuple[dict, dict]]:
        rows = []
        for r in client.list_runs(project_name=experiment, is_root=True):
            line = (r.inputs or {}).get("bank_line") or (r.inputs or {}).get("inputs", {}).get("bank_line")
            if r.outputs and line and "match_type" in r.outputs:
                rows.append((line, {k: r.outputs[k] for k in JUDGE_FIELDS}))
        return sorted(rows, key=lambda x: x[0]["id"])

    items: list[dict] = []

    def add(source, line, out, bucket, label, note):
        items.append({"id": f"{source}-{line['id']}", "source": source, "bank_line": line, "output": out,
                      "bucket": bucket, "human_label": label, "label_note": note})

    fails, by_bucket = [], {}
    for line, out in outputs(baseline_experiment):
        truth = data.case_by_id(line["id"])["truth"]
        b = _bucket(out, truth)
        if b == "ok":
            if sum(i["source"] == "baseline" and i["human_label"] for i in items) < 6:
                add("baseline", line, out, "ok", True, "Same decision as the answer key; reason consistent.")
        else:
            by_bucket.setdefault(b, []).append((line, out))
    while len(fails) < 12 and any(by_bucket.values()):  # round-robin over buckets for coverage
        for b in sorted(by_bucket):
            if by_bucket[b] and len(fails) < 12:
                fails.append((b, *by_bucket[b].pop(0)))
    for b, line, out in fails:
        truth = data.case_by_id(line["id"])["truth"]
        add("baseline", line, out, b, False,
            f"Answer key: {truth['match_type']} / {truth['exception_code']} {truth['match_ids']}, "
            f"approval={truth['needs_approval']}. The decision doesn't follow "
            f"{'POL-APR-003' if b == 'missed_approval' else truth['policy_ids'][0]}.")

    used = {i["bank_line"]["id"] for i in items}
    good = [(line, out) for line, out in outputs(improved_experiment)
            if _bucket(out, data.case_by_id(line["id"])["truth"]) == "ok"
            and data.case_by_id(line["id"])["truth"]["exception_code"] != "none" and line["id"] not in used]
    for line, out in good[:8]:
        add("improved", line, out, "ok", True, "Same decision as the answer key; applies and cites the policy.")
    # Misquotes go on matched fee/FX lines, where a "5% tolerance" sounds plausible next to a small difference.
    for line, out in [g for g in good[8:] if g[1]["exception_code"] in ("fee", "fx")][:4]:
        diff = abs(out["bank_amount"] - out["matched_total"])
        edited = {**out, "reason": out["reason"] + MISQUOTE.format(diff=diff)}
        add("edited", line, edited, "misquoted_policy", False,
            "Right decision, but the reason invents a 5% tolerance that POL-TOL-001 doesn't have.")

    JUDGE_GOLDEN_PATH.write_text(json.dumps(items, indent=1))
    return items
