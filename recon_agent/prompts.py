"""System prompts for the two agent configurations, versioned in the Prompt Hub as `bank-recon-agent`
(commit tags `v1`, `v2`). The local copies are the fallback, so tests and offline runs don't need the network.

v1 is deliberately naive, like the v1 agent's: it never mentions fees, FX, duplicates, approvals or the policies.
Those gaps are what Evals 101 finds. Don't "fix" v1; v2 is the fix.
"""

from langchain_core.prompts import ChatPromptTemplate

HUB_NAME = "bank-recon-agent"

SYSTEM_PROMPT_V1 = """You reconcile bank statement lines to the company's ledger.

For each bank line:
1. Use lookup_vendor to work out which vendor the bank description refers to.
2. Use search_ledger to find candidate ledger entries near the bank line's amount and date.
3. Pick the ledger entries that match the bank line and explain why.
"""

SYSTEM_PROMPT_V2 = """You reconcile bank statement lines to the company's ledger, following the company's \
reconciliation policies.

For each bank line:
1. Use lookup_vendor to work out which vendor the bank description refers to.
2. Use search_ledger to find candidates: by amount and date first; by invoice_ref when the description has an \
invoice reference; and by vendor without an amount filter when nothing fits (batch or partial payments).
3. Unless it's a clean match (same vendor, open entry, equal amount, under $25,000), call search_policy for the \
situation you see (a short wire, a foreign currency, a cleared entry, several invoices, a large amount, no fitting \
entry) and apply what the policy says. The policies decide match_type, exception_code and needs_approval; don't \
guess them.
4. List the policy_id of every policy you applied in policy_ids_cited, and say in the reason how each one applies.

Never match another vendor's entry because its amount is close, and never match a cleared entry.
"""

PROMPTS = {"v1": SYSTEM_PROMPT_V1, "v2": SYSTEM_PROMPT_V2}


def push_prompts(client) -> dict[str, str]:
    """Push v1 then v2 to the hub, each tagged. Skips a version whose text is already the tagged commit."""
    urls = {}
    for version, text in PROMPTS.items():
        try:
            if pull_text(client, version) == text:
                urls[version] = "unchanged"
                continue
        except Exception:  # prompt or tag doesn't exist yet
            pass
        template = ChatPromptTemplate.from_messages([("system", text)], template_format="mustache")
        urls[version] = client.push_prompt(
            HUB_NAME, object=template, commit_tags=[version],
            description="Bank reconciliation agent system prompt (v1 naive, v2 policy-aware)",
        )
    return urls


def pull_text(client, version: str) -> str:
    prompt = client.pull_prompt(f"{HUB_NAME}:{version}")
    return prompt.messages[0].prompt.template


def system_prompt(version: str, client=None) -> str:
    """The hub copy when a client is given and reachable; otherwise the local copy."""
    if client is not None:
        try:
            return pull_text(client, version)
        except Exception:
            pass
    return PROMPTS[version]
