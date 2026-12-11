"""The agent's three tools. They take structured parameters, never raw SQL: queries are parameterized, and the
arguments the model sends are validated here before use.

    lookup_vendor   bank description -> vendors whose known descriptors appear in it (vendor master + aliases)
    search_ledger   ledger entries by amount/date window, vendor, invoice ref (open and cleared, up to 10)
    search_policy   semantic search over the synthetic policy documents (in-memory vector store, built lazily)
"""

import sqlite3
from datetime import date, timedelta
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

from recon_agent import config, data
from recon_agent.env import GATEWAY_URL, model_key

POLICY_DIR = Path(__file__).resolve().parent / "policies"
LEDGER_COLUMNS = "id, vendor, amount, currency, foreign_amount, date, invoice_ref, status, cleared_by"


def _query(sql: str, params: tuple = ()) -> list[dict]:
    con = sqlite3.connect(data.db_path())  # one connection per call: tools run on evaluate()'s worker threads
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(sql, params)]
    finally:
        con.close()


@tool
def lookup_vendor(description: str) -> list[dict]:
    """Resolve a bank line description to vendors in the vendor master. Returns each vendor whose known bank
    descriptor (alias) appears in the description, with the alias that matched."""
    text = str(description).upper()
    rows = _query("SELECT v.id, v.name, a.alias FROM vendor_aliases a JOIN vendors v ON v.id = a.vendor_id")
    return [{"vendor_id": r["id"], "vendor": r["name"], "matched_alias": r["alias"]} for r in rows if r["alias"] in text]


@tool
def search_ledger(
    amount: float | None = None,
    bank_date: str | None = None,
    vendor: str | None = None,
    invoice_ref: str | None = None,
) -> list[dict]:
    """Search ledger entries (open and cleared). Every filter is optional; combine them:
    - amount: entries within ±2% of this USD amount, closest first
    - bank_date (YYYY-MM-DD): entries within ±5 days of this date
    - vendor: exact vendor name from lookup_vendor
    - invoice_ref: exact invoice reference, e.g. INV-12345
    Returns up to 25 entries with id, vendor, amount (USD), currency, foreign_amount, date, invoice_ref,
    status (open or cleared) and cleared_by (the bank line that cleared it)."""
    where, params = [], []
    if amount is not None:
        amount = float(amount)
        lo, hi = sorted((amount * (1 - config.AMOUNT_TOLERANCE), amount * (1 + config.AMOUNT_TOLERANCE)))
        where.append("amount BETWEEN ? AND ?")
        params += [lo, hi]
    if bank_date:
        try:
            day = date.fromisoformat(str(bank_date))
        except ValueError:
            return [{"error": f"bank_date must be YYYY-MM-DD, got {bank_date!r}"}]
        window = timedelta(days=config.DATE_WINDOW_DAYS)
        where.append("date BETWEEN ? AND ?")
        params += [(day - window).isoformat(), (day + window).isoformat()]
    if vendor:
        where.append("lower(vendor) = lower(?)")
        params.append(str(vendor))
    if invoice_ref:
        where.append("upper(invoice_ref) = upper(?)")
        params.append(str(invoice_ref).strip())
    sql = f"SELECT {LEDGER_COLUMNS} FROM ledger_entries"
    if where:
        sql += " WHERE " + " AND ".join(where)
    # Sort key is a bound parameter too; with no amount, the oldest entries come first.
    sql += " ORDER BY abs(amount - coalesce(?, amount)), date LIMIT 25"
    return _query(sql, (*params, amount))


_policy_store = None


def _policies() -> list[Document]:
    docs = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        front, body = path.read_text().split("---", 2)[1:]
        meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
        docs.append(Document(page_content=body.strip(), metadata={"policy_id": meta["policy_id"], "title": meta["title"]}))
    return docs


def policy_store() -> InMemoryVectorStore:
    """Embed the policies on first use (gateway embeddings). Eight short docs, so no chunking."""
    global _policy_store
    if _policy_store is None:
        embeddings = OpenAIEmbeddings(model=config.EMBEDDING_MODEL, base_url=GATEWAY_URL, api_key=model_key())
        _policy_store = InMemoryVectorStore.from_documents(_policies(), embeddings)
    return _policy_store


def retrieve_policies(query: str, k: int = 3) -> list[dict]:
    """Plain retrieval, shared by the tool and the single-step evaluation in Evals 201."""
    k = max(1, min(int(k), 8))
    hits = policy_store().similarity_search(str(query), k=k)
    return [{"policy_id": d.metadata["policy_id"], "title": d.metadata["title"], "text": d.page_content} for d in hits]


@tool
def search_policy(query: str, k: int = 3) -> list[dict]:
    """Search the reconciliation policies (fees, FX, approvals, duplicates, partial payments, batch payments,
    tolerances, unmatched lines). Returns the k most relevant policies with policy_id, title and full text.
    Cite the policy_id of every policy you apply."""
    return retrieve_policies(query, k)
