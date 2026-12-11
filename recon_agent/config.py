"""Everything a team would change to reuse the agent: model, matching window, approval tiers, version.

The thresholds here are the same numbers the synthetic policy documents state (`policies/*.md`).
The answer key uses them; the agent only learns them by reading the policies.
"""

import os

MODEL = os.getenv("RECON_MODEL", "gpt-5.6-luna")
EMBEDDING_MODEL = "text-embedding-3-small"
APP_VERSION = "2.0.0"

AMOUNT_TOLERANCE = 0.02  # search_ledger shortlists entries within ±2% of an amount
DATE_WINDOW_DAYS = 5  # ...and within ±5 days of a date
FEE_MAX = 50.00  # POL-FEE-002: a shortfall up to $50 on a wire is a bank fee
FX_MAX_PCT = 0.02  # POL-FX-004: up to 2% difference on a foreign-currency line is an FX difference

# POL-APR-003, tiered approval matrix (synthetic example)
APPROVAL_ALWAYS = 100_000  # any match at or above this needs approval
APPROVAL_IF_EXCEPTION = 25_000  # at or above this, a match with an amount exception needs approval
AMOUNT_EXCEPTIONS = ("fee", "fx", "partial_payment")

MAX_AGENT_STEPS = 12  # hard cap on model/tool steps per bank line


def requires_approval(amount: float, matched: bool, exception_code: str) -> bool:
    """The approval rule from POL-APR-003 and POL-DUP-005, as code."""
    if exception_code == "duplicate":
        return True
    if not matched:
        return False
    amount = abs(amount)
    return amount >= APPROVAL_ALWAYS or (amount >= APPROVAL_IF_EXCEPTION and exception_code in AMOUNT_EXCEPTIONS)
