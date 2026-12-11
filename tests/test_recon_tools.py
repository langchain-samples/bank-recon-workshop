import os

import pytest

from recon_agent import data
from recon_agent.tools import _policies, lookup_vendor, search_ledger

GOLDEN = data.cases("golden")
BY_ID = {e["id"]: e for e in data.ledger()}


def _ids(**kw):
    return {e["id"] for e in search_ledger.invoke(kw)}


def test_lookup_vendor_resolves_the_right_vendor():
    for c in GOLDEN:
        for i in c["truth"]["match_ids"]:
            names = [v["vendor"] for v in lookup_vendor.invoke({"description": c["bank_line"]["description"]})]
            assert BY_ID[i]["vendor"] in names, c


def test_amount_and_date_search_shortlists_the_answer():
    for c in GOLDEN:
        if c["truth"]["slice"] in ("exact", "fuzzy_name", "fee_deducted", "decoy", "high_value", "fx"):
            line = c["bank_line"]
            assert set(c["truth"]["match_ids"]) <= _ids(amount=line["amount"], bank_date=line["date"]), c


def test_vendor_search_finds_every_invoice_of_a_batch():
    for c in GOLDEN:
        if c["truth"]["slice"] == "one_to_many":
            vendor = BY_ID[c["truth"]["match_ids"][0]]["vendor"]
            assert set(c["truth"]["match_ids"]) <= _ids(vendor=vendor, bank_date=c["bank_line"]["date"]), c


def test_invoice_ref_search_finds_partial_payments_and_cleared_duplicates():
    for c in GOLDEN:
        if c["truth"]["slice"] in ("partial_payment", "duplicate"):
            ref = c["bank_line"]["description"].split()[-1]
            hits = search_ledger.invoke({"invoice_ref": ref})
            assert len(hits) == 1, c
            assert hits[0]["status"] == ("cleared" if c["truth"]["slice"] == "duplicate" else "open")


def test_search_ledger_treats_arguments_as_data():
    assert search_ledger.invoke({"vendor": "Acme Corp' OR '1'='1"}) == []
    assert "error" in search_ledger.invoke({"bank_date": "yesterday"})[0]


def test_every_policy_has_an_id_and_title():
    ids = [d.metadata["policy_id"] for d in _policies()]
    assert len(ids) == len(set(ids)) == 8


def _gateway_available():
    try:
        from recon_agent.env import load_env
        load_env()
        return bool(os.getenv("LANGSMITH_API_KEY"))
    except RuntimeError:
        return False


@pytest.mark.skipif(not _gateway_available(), reason="needs gateway credentials for embeddings")
def test_search_policy_finds_the_fee_policy():
    from recon_agent.tools import search_policy
    hits = search_policy.invoke({"query": "wire arrived $25 short of the invoice, bank charge deducted"})
    assert hits[0]["policy_id"] == "POL-FEE-002"
