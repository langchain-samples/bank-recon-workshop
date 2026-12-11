"""The reconciliation agent: one bank line in, a match decision out.

    bank line -> lookup_vendor   (SQLite vendor master + aliases)
              -> search_ledger   (SQLite ledger: amount/date window, vendor, invoice ref)
              -> search_policy   (vector store over the policy docs; `improved` only)
              -> LLM decides -> MatchResult -> enriched with the matched amounts and the tool calls (code)

Two configurations:
    baseline  prompt v1 (naive), no search_policy
    improved  prompt v2 (applies and cites the policies), with search_policy

`run_match` is the production entrypoint and the root run of every trace.
"""

import json
from typing import Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_openai import ChatOpenAI
from langsmith import Client, get_current_run_tree, traceable
from pydantic import BaseModel, Field

from recon_agent import config, data, prompts
from recon_agent.env import GATEWAY_URL, load_env, model_key
from recon_agent.tools import lookup_vendor, search_ledger, search_policy

# Before any call: @traceable decides whether to trace (and to which project) before run_match's body runs.
load_env()

CONFIGS = {
    "baseline": {"prompt": "v1", "tools": [lookup_vendor, search_ledger]},
    "improved": {"prompt": "v2", "tools": [lookup_vendor, search_ledger, search_policy]},
}
TOOL_NAMES = {"lookup_vendor", "search_ledger", "search_policy"}


class MatchResult(BaseModel):
    match_ids: list[str] = Field(description="Ledger entry ids matched to this bank line (empty if none).")
    match_type: Literal["one_to_one", "one_to_many", "partial", "none"] = Field(
        description="one_to_one, one_to_many (one payment, several entries), partial, or none.")
    exception_code: Literal["none", "fee", "fx", "duplicate", "no_match", "partial_payment", "needs_approval"] = Field(
        description="The exception category, or none for a clean match.")
    needs_approval: bool = Field(description="True if a person must approve this before it posts.")
    policy_ids_cited: list[str] = Field(description="policy_id of each policy applied (empty if none).")
    confidence: float = Field(ge=0, le=1, description="How confident you are, from 0 to 1.")
    reason: str = Field(description="Why, citing the evidence.")


def build_agent(config_name: str = "baseline", client=None):
    """The system prompt comes from the Prompt Hub (`bank-recon-agent:v1`/`:v2`); the local copy is the fallback."""
    load_env()
    cfg = CONFIGS[config_name]
    client = client or Client()
    # gpt-5.6-luna only supports tools with reasoning on the Responses API.
    model = ChatOpenAI(model=config.MODEL, base_url=GATEWAY_URL, api_key=model_key(), use_responses_api=True)
    return create_agent(
        model,
        tools=cfg["tools"],
        system_prompt=prompts.system_prompt(cfg["prompt"], client),
        # As a tool call, not the provider's JSON mode: native mode sometimes returned two JSON objects back to
        # back and failed ~10% of runs. ToolStrategy hands a malformed answer back to the model to retry.
        response_format=ToolStrategy(MatchResult),
        name=f"recon_{config_name}",
    )


_agents: dict[str, object] = {}


def tool_calls(messages) -> list[dict]:
    """The agent's tool calls in order, as {name, args}. Skips the structured-output call."""
    return [
        {"name": tc["name"], "args": tc["args"]}
        for m in messages
        for tc in (getattr(m, "tool_calls", None) or [])
        if tc["name"] in TOOL_NAMES
    ]


@traceable(name="reconciliation_agent", metadata={"app_version": config.APP_VERSION, "model": config.MODEL})
def run_match(bank_line: dict, config_name: str = "baseline") -> dict:
    """Match one bank line. Returns the agent's decision plus the amounts it implies and the tool calls it made."""
    run = get_current_run_tree()
    if run is not None:
        run.metadata["agent_config"] = config_name
    if config_name not in _agents:
        _agents[config_name] = build_agent(config_name)
    result = _agents[config_name].invoke(
        {"messages": [{"role": "user", "content": json.dumps(bank_line)}]},
        config={"recursion_limit": 2 * config.MAX_AGENT_STEPS + 1},
    )
    decision: MatchResult = result["structured_response"]

    # Don't trust ids from the model: keep only ones that exist in the ledger.
    by_id = {e["id"]: e for e in data.ledger()}
    matched = [by_id[i] for i in decision.match_ids if i in by_id]
    return {
        **decision.model_dump(),
        "unknown_ids": [i for i in decision.match_ids if i not in by_id],
        "bank_amount": bank_line["amount"],
        "matched_total": round(sum(e["amount"] for e in matched), 2),
        "matched_vendors": sorted({e["vendor"] for e in matched}),
        "tool_calls": tool_calls(result["messages"]),
    }
