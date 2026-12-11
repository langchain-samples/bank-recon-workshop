"""Monitoring as code for the agent: online evaluators, annotation queues, and the automations between them.

The SDK creates annotation queues; attaching an evaluator
to a project and creating an automation are "run rules" in the REST API (POST /api/v1/runs/rules,
GET /api/v2/runs/rules). Rules don't backfill, so traffic sent before them is scored with `score_existing`.

    setup(client, project)            idempotent: 2 queues + 3 code evaluator rules + 2 automations + LLM judge
    teardown(client, project)         delete those (leaves the project and its traces)
    score_existing(client, project)   score already-sent traces with the same code evaluators
"""

import asyncio
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any

from langsmith import Client

from recon_agent import config, datasets, evals201
from recon_agent import evaluators as ev

ROOT_RUN_NAME = "reconciliation_agent"
ROOT_FILTER = f'and(eq(is_root, true), eq(name, "{ROOT_RUN_NAME}"))'

EVALUATOR_RULES = {
    "amounts_reconcile": (ev.AMOUNTS_RECONCILE_SOURCE, ev.amounts_reconcile),
    "approval_policy": (ev.APPROVAL_POLICY_SOURCE, ev.approval_policy),
    "policy_cited": (ev.POLICY_CITED_SOURCE, ev.policy_cited),
}

QUEUES = {
    "bank-recon-match-review": (
        "Decisions whose matched amounts don't fit their match type and exception.",
        "Open the trace. Check the bank line against what search_ledger returned. Score 1 if the agent's decision "
        f"is right, 0 if not. If wrong, correct the output (match_ids, match_type, exception_code, needs_approval) "
        f"and add the run to the '{datasets.REGRESSIONS}' dataset.",
    ),
    "bank-recon-approval": (
        "Matches the tiered approval matrix (example policy POL-APR-003) says need a second approver, posted without one.",
        "Second-person review. Confirm the match is right, then approve (1) or reject (0) it.",
    ),
}
QUEUE_RULES = {  # automation name -> (feedback key that triggers it, queue)
    "route-amount-mismatch-to-review": ("amounts_reconcile", "bank-recon-match-review"),
    "route-missing-approval-to-approver": ("approval_policy", "bank-recon-approval"),
}

# The LLM judge is the aligned `policy_grounded` from Evals 201. The policies go into the prompt itself; the
# evaluator maps the run's input and output onto {input} / {output}.
JUDGE_NAME = "policy_grounded"
JUDGE_PROMPT = "bank-recon-policy-grounded"
JUDGE_SAMPLING = 0.25
JUDGE_SCHEMA = {
    "title": JUDGE_NAME,
    "description": "Whether the reconciliation decision follows the company's policies.",
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "description": "A concise reasoning for the verdict."},
        # Evals 201 found a vaguely described verdict field contradicting its own reasoning: keep this description.
        JUDGE_NAME: {"type": "boolean", "description": "False if the decision breaks any rubric rule; True only if it follows the policies."},
    },
    "required": ["reasoning", JUDGE_NAME],
}


def judge_prompt_text() -> str:
    return (evals201.POLICY_GROUNDED_PROMPT.replace("{policies}", evals201.policies_text())
            .replace("{bank_line}", "{input}").replace("{decision}", "{output}"))


def _sync(coro):
    """Run one async SDK call from sync code, including inside a Jupyter cell's running loop."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def ls(client: Client, method: str, path: str, **kw: Any) -> Any:
    """One REST call through the LangSmith client (adds auth). `path` starts with /api/."""
    response = client.request_with_retries(method, path, **kw)
    return response.json() if response.content else None


def project_id(client: Client, name: str) -> str:
    if not client.has_project(name):
        client.create_project(name)
    return str(client.read_project(project_name=name).id)


def list_rules(client: Client, pid: str) -> list[dict]:
    rules, cursor = [], None
    while True:
        params = {"project_id": pid, "type": "PROJECT", "page_size": 100, **({"cursor": cursor} if cursor else {})}
        page = ls(client, "GET", "/api/v2/runs/rules", params=params) or {}
        rules += page.get("items") or []
        cursor = page.get("next_cursor")
        if not cursor:
            return rules


def _queue(client: Client, name: str):
    return next(iter(client.list_annotation_queues(name=name)), None)


def _judge_evaluator_ids(client: Client, unattached_only: bool = False) -> list[str]:
    async def find():
        return [str(e.id) async for e in client.evaluators.list(name_contains=JUDGE_NAME, type="llm")
                if e.name == JUDGE_NAME and not (unattached_only and e.run_rules)]
    return _sync(find())


def add_judge(client: Client, pid: str) -> str:
    """Push the judge prompt, create the LLM evaluator, attach it at 25%. Returns the evaluator id."""
    from langchain_core.prompts.structured import StructuredPrompt
    from langchain_openai import ChatOpenAI

    evaluator_id = next(iter(_judge_evaluator_ids(client)), None)
    if not evaluator_id:
        with warnings.catch_warnings():  # StructuredPrompt is marked beta; it's what LLM evaluators use
            warnings.simplefilter("ignore")
            prompt = StructuredPrompt([("human", judge_prompt_text())], JUDGE_SCHEMA)
        # The key is a placeholder: it isn't saved with the prompt. LangSmith runs the judge with the
        # workspace's stored OPENAI_API_KEY.
        model = ChatOpenAI(model=config.MODEL, api_key="placeholder-not-saved")
        client.push_prompt(JUDGE_PROMPT, object=prompt | model)
        created = _sync(client.evaluators.create(
            name=JUDGE_NAME,
            type="llm",
            llm_evaluator={"prompt_repo_handle": JUDGE_PROMPT, "commit_hash_or_tag": "latest",
                           "variable_mapping": {"input": "input", "output": "output"}},
        ))
        evaluator_id = str(created.evaluator.id)
    body = {"display_name": JUDGE_NAME, "session_id": pid, "sampling_rate": JUDGE_SAMPLING,
            "filter": ROOT_FILTER, "evaluator_id": evaluator_id}
    rule = ls(client, "POST", "/api/v1/runs/rules", json=body) or {}
    # The rule gets its own copy of the evaluator, so the one created above is left unattached: delete it, or
    # every setup leaves a duplicate on the Evaluators page.
    attached = rule.get("evaluator_id") or next(
        (r["evaluator_id"] for r in list_rules(client, pid) if r.get("display_name") == JUDGE_NAME), evaluator_id)
    for other in set(_judge_evaluator_ids(client, unattached_only=True)) - {attached}:
        _delete_evaluator(client, other)
    return attached


def _delete_evaluator(client: Client, evaluator_id: str) -> None:
    """LangSmith deletes the evaluator but can still answer 404 'Evaluator not found': that counts as done."""
    try:
        _sync(client.evaluators.delete(evaluator_id, delete_run_rules=True))
    except Exception as exc:
        if "not found" not in str(exc).lower():
            raise


def setup(client: Client, project: str) -> dict:
    """Create whatever is missing. Running it twice changes nothing."""
    pid = project_id(client, project)
    datasets.ensure_regressions(client)  # the review queue's instructions point at it
    queues = {}
    for name, (description, instructions) in QUEUES.items():
        q = _queue(client, name) or client.create_annotation_queue(
            name=name, description=description, rubric_instructions=instructions)
        queues[name] = str(q.id)

    existing = {r.get("display_name") for r in list_rules(client, pid)}
    created = []
    for name, (code, _) in EVALUATOR_RULES.items():
        if name not in existing:
            ls(client, "POST", "/api/v1/runs/rules", json={
                "display_name": name, "session_id": pid, "sampling_rate": 1.0, "filter": ROOT_FILTER,
                "code_evaluators": [{"code": code, "language": "python"}], "is_tracing_disabled": False})
            created.append(name)
    for name, (key, queue) in QUEUE_RULES.items():
        if name not in existing:
            ls(client, "POST", "/api/v1/runs/rules", json={
                "display_name": name, "session_id": pid, "sampling_rate": 1.0,
                "filter": f'and(eq(is_root, true), eq(feedback_key, "{key}"), eq(feedback_score, 0))',
                "add_to_annotation_queue_id": queues[queue]})
            created.append(name)
    if JUDGE_NAME not in existing:
        add_judge(client, pid)
        created.append(f"{JUDGE_NAME} (LLM judge, {JUDGE_SAMPLING:.0%})")
    return {"project_id": pid, "queues": queues, "rules_created": created}


def teardown(client: Client, project: str) -> list[str]:
    """Remove the rules, queues, judge evaluator and judge prompt. Tolerates any of them being gone already."""
    removed, evaluator_ids = [], set()
    if client.has_project(project):
        pid = project_id(client, project)
        ours = set(EVALUATOR_RULES) | set(QUEUE_RULES) | {JUDGE_NAME}
        for rule in list_rules(client, pid):
            if rule.get("display_name") in ours:
                ls(client, "DELETE", f"/api/v1/runs/rules/{rule['id']}")
                removed.append(rule["display_name"])
                if rule.get("evaluator_id"):
                    evaluator_ids.add(rule["evaluator_id"])
    for name in QUEUES:
        q = _queue(client, name)
        if q:
            client.delete_annotation_queue(q.id)
            removed.append(name)
    # Also delete the evaluators behind those rules, and every copy of the judge, so the workspace Evaluators
    # page can't pile up duplicates across resets. Some may already be gone with their rule.
    evaluator_ids |= set(_judge_evaluator_ids(client))
    for evaluator_id in evaluator_ids:
        _delete_evaluator(client, evaluator_id)
    if evaluator_ids:
        removed.append(f"{len(evaluator_ids)} evaluators")
    if client.get_prompt(JUDGE_PROMPT):  # delete_prompt doesn't fail on a missing prompt, so check first
        client.delete_prompt(JUDGE_PROMPT)
        removed.append(f"{JUDGE_PROMPT} prompt")
    return removed


def score_existing(client: Client, project: str, tag: str = "seed", days: float = 3) -> dict[str, int]:
    """Run the code evaluators over already-sent root runs and write their feedback. Safe to rerun.
    Returns how many runs each check flagged (score 0)."""
    pid = project_id(client, project)
    runs = list(client.list_runs(
        project_id=pid, is_root=True,
        filter=f'and(eq(name, "{ROOT_RUN_NAME}"), has(tags, "{tag}"))',
        start_time=datetime.now(timezone.utc) - timedelta(days=days)))
    keys = list(EVALUATOR_RULES)
    already = ({(str(f.run_id), f.key) for f in client.list_feedback(run_ids=[r.id for r in runs], feedback_key=keys)}
               if runs else set())
    flagged = dict.fromkeys(keys, 0)
    for run in runs:
        for key, (_, fn) in EVALUATOR_RULES.items():
            score = fn({"outputs": run.outputs})[key]
            if (str(run.id), key) not in already:
                client.create_feedback(run.id, key=key, score=score, session_id=pid, comment="scored after the fact")
            flagged[key] += score == 0
    return flagged
