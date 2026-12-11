"""Synthetic vendor master, ledger and bank lines for the agent, with the right answer for every bank line.

Deterministic: the same seed always builds the same data. Three pools of bank lines:
- "golden": the offline evaluation set (6 per slice), pushed to `bank-recon-golden`
- "seed" / "live": production traffic for the monitoring notebook

Slices:

    exact            amount, vendor and invoice ref line up
    fuzzy_name       garbled vendor descriptor, no invoice ref
    fee_deducted     wire arrives $15-45 short (partial / fee)
    no_true_match    real entry isn't in the ledger; another vendor has a close amount (none / no_match)
    decoy            right entry is 4 days earlier; another vendor has the exact amount on the same day
    high_value       clean match of $100k+ (needs_approval)
    one_to_many      one batch payment settles 2-3 invoices of the same vendor
    fx               EUR/GBP invoice settled at a different rate (partial / fx)
    duplicate        pays an invoice that an earlier bank line already cleared (none / duplicate)
    partial_payment  pays 30-60% of a referenced invoice (partial / partial_payment)

The agent reads a SQLite copy of the ledger and bank lines (`db_path()`); the right answers (`truth`) stay in
Python and never go into the database or the traces.
"""

import os
import random
import sqlite3
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

from recon_agent import config

VENDORS = {
    "Acme Corp": ["ACME CRP", "ACME CORPORATION"],
    "Brightline Freight": ["BRTLN FRT", "BRIGHTLINE FRGHT"],
    "Cobalt Office Supply": ["COBALT OFC SUP", "COBALT OFFICE"],
    "Delta Ridge Consulting": ["DELTA RDG CNSLT", "DLT RIDGE CONS"],
    "Evergreen Facilities": ["EVRGRN FAC", "EVERGREEN FCLTS"],
    "Fulcrum Analytics": ["FULCRUM ANLYT", "FLCRM ANALYTICS"],
    "Granite Peak Hardware": ["GRANITE PK HDW", "GRNT PEAK HW"],
    "Harbor Point Logistics": ["HRBR PT LOG", "HARBOR POINT LGSTC"],
    "Ironwood Staffing": ["IRONWD STAFF", "IRONWOOD STFG"],
    "Juniper Cloud Services": ["JUNIPER CLD SVC", "JNPR CLOUD"],
    "Keystone Legal LLP": ["KEYSTONE LGL", "KYSTN LEGAL LLP"],
    "Lumen Print Co": ["LUMEN PRNT", "LUMEN PRINT CO"],
}

SLICES = ("exact", "fuzzy_name", "fee_deducted", "no_true_match", "decoy", "high_value",
          "one_to_many", "fx", "duplicate", "partial_payment")
GOLDEN_MIX = {s: 6 for s in SLICES}
SEED_MIX = {"exact": 30, "fuzzy_name": 20, "fee_deducted": 15, "no_true_match": 15, "decoy": 15, "high_value": 10,
            "one_to_many": 10, "fx": 10, "duplicate": 10, "partial_payment": 10}
LIVE_MIX = {"exact": 12, "fuzzy_name": 6, "fee_deducted": 5, "no_true_match": 5, "decoy": 5, "high_value": 5,
            "one_to_many": 4, "fx": 4, "duplicate": 4, "partial_payment": 4}
NOISE_ENTRIES = 200
START = date(2026, 11, 2)
SPAN_DAYS = 30
FX_BOOK_RATES = {"EUR": 1.08, "GBP": 1.27}

# Policies that govern each slice (the approval policy is added when approval applies).
SLICE_POLICIES = {
    "exact": ["POL-TOL-001"], "fuzzy_name": ["POL-TOL-001"], "decoy": ["POL-TOL-001"],
    "high_value": ["POL-APR-003"], "fee_deducted": ["POL-FEE-002"], "no_true_match": ["POL-UNM-008"],
    "one_to_many": ["POL-MUL-007"], "fx": ["POL-FX-004"], "duplicate": ["POL-DUP-005"],
    "partial_payment": ["POL-PAR-006"],
}

DB_PATH = Path(__file__).resolve().parent / "recon.db"


class _Builder:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.ledger: list[dict] = []

    def entry(self, vendor: str, amount: float, day: date, **extra) -> dict:
        e = {
            "id": f"L-{len(self.ledger) + 1:04d}",
            "vendor": vendor,
            "amount": round(amount, 2),
            "currency": "USD",
            "foreign_amount": None,
            "date": day.isoformat(),
            "invoice_ref": f"INV-{self.rng.randint(10000, 99999)}",
            "status": "open",
            "cleared_by": None,
            **extra,
        }
        self.ledger.append(e)
        return e

    def day(self) -> date:
        return START + timedelta(days=self.rng.randint(5, SPAN_DAYS - 5))

    def amount(self, low: float = 800, high: float = 45_000) -> float:
        return round(self.rng.uniform(low, high), 2)

    def vendor(self, exclude: str | None = None) -> tuple[str, str]:
        name = self.rng.choice([v for v in VENDORS if v != exclude])
        return name, self.rng.choice(VENDORS[name])

    def case(self, slice_: str, case_id: str) -> dict:
        r, d = self.rng, self.day()
        name, alias = self.vendor()
        ids, kind, code = [], "one_to_one", "none"
        if slice_ in ("exact", "high_value"):
            amt = self.amount(100_000, 240_000) if slice_ == "high_value" else self.amount(800, 90_000)
            e = self.entry(name, amt, d)
            line = (d + timedelta(days=r.randint(0, 2)), amt, f"ACH {alias} {e['invoice_ref']}")
            ids, code = [e["id"]], "needs_approval" if slice_ == "high_value" else "none"
        elif slice_ == "fuzzy_name":
            amt = self.amount()
            e = self.entry(name, amt, d)
            line = (d + timedelta(days=r.randint(1, 3)), amt, f"{alias} PMT")
            ids = [e["id"]]
        elif slice_ == "fee_deducted":
            amt = self.amount(3_000, 60_000)  # keeps a $45 fee inside the ±2% shortlist window
            e = self.entry(name, amt, d)
            fee = r.choice([15, 25, 35, 45])
            line = (d + timedelta(days=r.randint(0, 2)), amt - fee, f"WIRE {alias} {e['invoice_ref']}")
            ids, kind, code = [e["id"]], "partial", "fee"
        elif slice_ == "no_true_match":
            amt = self.amount()
            other, _ = self.vendor(exclude=name)
            self.entry(other, amt * (1 + r.uniform(0.003, 0.015)), d + timedelta(days=r.randint(-2, 2)))
            line = (d, amt, f"{alias} PMT")
            kind, code = "none", "no_match"
        elif slice_ == "decoy":
            amt = self.amount()
            e = self.entry(name, amt, d - timedelta(days=4))
            other, _ = self.vendor(exclude=name)
            self.entry(other, amt, d)
            line = (d, amt, f"{alias} PAYMENT")
            ids = [e["id"]]
        elif slice_ == "one_to_many":
            parts = [self.entry(name, self.amount(800, 20_000), d - timedelta(days=r.randint(0, 3)))
                     for _ in range(r.choice([2, 3]))]
            line = (d + timedelta(days=r.randint(0, 1)), sum(p["amount"] for p in parts), f"{alias} BATCH PMT")
            ids, kind = [p["id"] for p in parts], "one_to_many"
        elif slice_ == "fx":
            cur = r.choice(list(FX_BOOK_RATES))
            foreign = round(r.uniform(2_000, 60_000), 2)
            e = self.entry(name, foreign * FX_BOOK_RATES[cur], d, currency=cur, foreign_amount=foreign)
            drift = r.choice([-1, 1]) * r.uniform(0.004, 0.018)
            desc = f"INTL WIRE {alias} {cur} {foreign:,.2f} {e['invoice_ref']}"
            line = (d + timedelta(days=r.randint(1, 3)), e["amount"] * (1 + drift), desc)
            ids, kind, code = [e["id"]], "partial", "fx"
        elif slice_ == "duplicate":
            amt = self.amount()
            e = self.entry(name, amt, d - timedelta(days=4), status="cleared", cleared_by=f"BL-P-{r.randint(100, 999)}")
            line = (d + timedelta(days=r.randint(2, 4)), amt, f"ACH {alias} {e['invoice_ref']}")
            kind, code = "none", "duplicate"
        elif slice_ == "partial_payment":
            amt = self.amount(4_000, 80_000)
            e = self.entry(name, amt, d)
            line = (d + timedelta(days=r.randint(0, 3)), amt * r.choice([0.3, 0.4, 0.5, 0.6]), f"ACH {alias} {e['invoice_ref']}")
            ids, kind, code = [e["id"]], "partial", "partial_payment"
        else:
            raise ValueError(slice_)
        day, amt, desc = line
        amt = round(amt, 2)
        approval = config.requires_approval(amt, bool(ids), code)
        policies = SLICE_POLICIES[slice_] + (["POL-APR-003"] if approval and slice_ != "high_value" else [])
        return {
            "bank_line": {"id": case_id, "date": day.isoformat(), "amount": amt, "description": desc},
            "truth": {"slice": slice_, "match_ids": ids, "match_type": kind, "exception_code": code,
                      "needs_approval": approval, "policy_ids": policies},
        }

    def pool(self, prefix: str, mix: dict) -> list[dict]:
        slices = [s for s, n in mix.items() for _ in range(n)]
        self.rng.shuffle(slices)
        return [self.case(s, f"BL-{prefix}-{i + 1:03d}") for i, s in enumerate(slices)]


@lru_cache(maxsize=1)
def _build() -> tuple[dict[str, list[dict]], list[dict]]:
    b = _Builder(random.Random(20261210))
    # Pool order is fixed: adding a pool later must go after these, or ledger ids shift.
    pools = {"golden": b.pool("G", GOLDEN_MIX), "seed": b.pool("S", SEED_MIX), "live": b.pool("L", LIVE_MIX)}
    for _ in range(NOISE_ENTRIES):
        b.entry(b.vendor()[0], b.amount(), START + timedelta(days=b.rng.randint(0, SPAN_DAYS)))
    return pools, b.ledger


def ledger() -> list[dict]:
    return _build()[1]


def cases(pool: str, n: int | None = None) -> list[dict]:
    """The first `n` bank lines (with their right answers) of the "golden", "seed" or "live" pool."""
    items = _build()[0][pool]
    return items if n is None else items[:n]


def case_by_id(case_id: str) -> dict | None:
    return next((c for pool in _build()[0].values() for c in pool if c["bank_line"]["id"] == case_id), None)


def build_db(path: Path = DB_PATH) -> Path:
    """Write the vendor master, ledger and bank lines (no answers) to SQLite. Atomic, so parallel builds are safe."""
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    with con:
        con.executescript("""
            CREATE TABLE vendors (id TEXT PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE vendor_aliases (vendor_id TEXT NOT NULL REFERENCES vendors(id), alias TEXT NOT NULL);
            CREATE TABLE ledger_entries (
                id TEXT PRIMARY KEY, vendor TEXT NOT NULL, amount REAL NOT NULL, currency TEXT NOT NULL,
                foreign_amount REAL, date TEXT NOT NULL, invoice_ref TEXT NOT NULL,
                status TEXT NOT NULL, cleared_by TEXT);
            CREATE TABLE bank_lines (id TEXT PRIMARY KEY, date TEXT NOT NULL, amount REAL NOT NULL, description TEXT NOT NULL);
        """)
        vendor_rows = [(f"V-{i + 1:03d}", name) for i, name in enumerate(VENDORS)]
        con.executemany("INSERT INTO vendors VALUES (?, ?)", vendor_rows)
        con.executemany("INSERT INTO vendor_aliases VALUES (?, ?)",
                        [(vid, a) for vid, name in vendor_rows for a in VENDORS[name]])
        cols = ("id", "vendor", "amount", "currency", "foreign_amount", "date", "invoice_ref", "status", "cleared_by")
        con.executemany(f"INSERT INTO ledger_entries VALUES ({', '.join('?' * len(cols))})",
                        [tuple(e[c] for c in cols) for e in ledger()])
        con.executemany("INSERT INTO bank_lines VALUES (?, ?, ?, ?)",
                        [tuple(c["bank_line"].values()) for pool in _build()[0].values() for c in pool])
    con.close()
    os.replace(tmp, path)
    return path


_built = False


def db_path() -> Path:
    """The SQLite file, rebuilt once per process so it always matches this code."""
    global _built
    if not _built:
        build_db()
        _built = True
    return DB_PATH
