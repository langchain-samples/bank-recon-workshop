import sqlite3

from recon_agent import config, data


def test_data_is_deterministic():
    assert data.cases("golden", 5) == data.cases("golden", 5)
    assert len(data.cases("golden")) == 60
    assert {c["truth"]["slice"] for c in data.cases("golden")} == set(data.SLICES)


def test_every_answer_points_at_real_entries():
    by_id = {e["id"]: e for e in data.ledger()}
    for pool in ("golden", "seed", "live"):
        for c in data.cases(pool):
            for i in c["truth"]["match_ids"]:
                assert by_id[i]["status"] == "open", c


def test_answer_key_agrees_with_the_approval_rule():
    for c in data.cases("golden"):
        t = c["truth"]
        assert t["needs_approval"] == config.requires_approval(c["bank_line"]["amount"], bool(t["match_ids"]), t["exception_code"])


def test_database_has_no_answers():
    con = sqlite3.connect(data.db_path())
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    bank_cols = {r[1] for r in con.execute("PRAGMA table_info(bank_lines)")}
    n_ledger = con.execute("SELECT count(*) FROM ledger_entries").fetchone()[0]
    con.close()
    assert tables == {"vendors", "vendor_aliases", "ledger_entries", "bank_lines"}
    assert bank_cols == {"id", "date", "amount", "description"}
    assert n_ledger == len(data.ledger())
