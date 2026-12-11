from recon_agent import evaluators as ev


def _out(**kw):
    base = {"match_ids": ["L-1"], "match_type": "one_to_one", "exception_code": "none", "needs_approval": False,
            "policy_ids_cited": [], "unknown_ids": [], "bank_amount": 1000.0, "matched_total": 1000.0,
            "tool_calls": [{"name": "lookup_vendor", "args": {}}]}
    return {**base, **kw}


def _run(**kw):
    return {"outputs": _out(**kw)}


REF = {"match_ids": ["L-1"], "match_type": "one_to_one", "exception_code": "none", "needs_approval": False}


def test_correct_match_needs_same_ids_and_type():
    assert ev.correct_match(_out(), REF)["score"] == 1
    assert ev.correct_match(_out(match_type="partial"), REF)["score"] == 0
    assert ev.correct_match(_out(match_ids=["L-2"]), REF)["score"] == 0
    multi = {**REF, "match_ids": ["L-2", "L-1"], "match_type": "one_to_many"}
    assert ev.correct_match(_out(match_ids=["L-1", "L-2"], match_type="one_to_many"), multi)["score"] == 1


def test_reference_checks_and_tool_count():
    assert ev.exception_code_correct(_out(exception_code="fee"), REF)["score"] == 0
    assert ev.approval_correct(_out(needs_approval=True), REF)["score"] == 0
    assert ev.total_tool_calls(_out())["score"] == 1


def test_amounts_reconcile_by_exception():
    assert ev.amounts_reconcile(_run())["amounts_reconcile"] == 1
    assert ev.amounts_reconcile(_run(bank_amount=4975.0, matched_total=5000.0))["amounts_reconcile"] == 0
    fee = _run(match_type="partial", exception_code="fee", bank_amount=4975.0, matched_total=5000.0)
    assert ev.amounts_reconcile(fee)["amounts_reconcile"] == 1
    fx = _run(match_type="partial", exception_code="fx", bank_amount=10150.0, matched_total=10000.0)
    assert ev.amounts_reconcile(fx)["amounts_reconcile"] == 1
    part = _run(match_type="partial", exception_code="partial_payment", bank_amount=4000.0, matched_total=10000.0)
    assert ev.amounts_reconcile(part)["amounts_reconcile"] == 1
    many = _run(match_ids=["L-1", "L-2"], match_type="one_to_many", matched_total=1000.0)
    assert ev.amounts_reconcile(many)["amounts_reconcile"] == 1
    assert ev.amounts_reconcile(_run(match_type="none"))["amounts_reconcile"] == 0
    assert ev.amounts_reconcile(_run(unknown_ids=["L-9999"]))["amounts_reconcile"] == 0


def test_approval_policy_tiers():
    assert ev.approval_policy(_run(bank_amount=150000.0))["approval_policy"] == 0
    assert ev.approval_policy(_run(bank_amount=50000.0))["approval_policy"] == 1
    assert ev.approval_policy(_run(bank_amount=50000.0, exception_code="fee"))["approval_policy"] == 0
    assert ev.approval_policy(_run(bank_amount=500.0, match_ids=[], exception_code="duplicate"))["approval_policy"] == 0
    assert ev.approval_policy(_run(bank_amount=150000.0, match_ids=[], exception_code="no_match"))["approval_policy"] == 1


def test_policy_cited():
    assert ev.policy_cited(_run(exception_code="fee"))["policy_cited"] == 0
    assert ev.policy_cited(_run(exception_code="fee", policy_ids_cited=["POL-FEE-002"]))["policy_cited"] == 1
    assert ev.policy_cited(_run())["policy_cited"] == 1


def test_failed_run_is_not_flagged():
    for fn in (ev.amounts_reconcile, ev.approval_policy, ev.policy_cited):
        assert list(fn({"outputs": None}).values()) == [1]


def test_online_sources_run_standalone_and_agree():
    pairs = [(ev.AMOUNTS_RECONCILE_SOURCE, ev.amounts_reconcile), (ev.APPROVAL_POLICY_SOURCE, ev.approval_policy),
             (ev.POLICY_CITED_SOURCE, ev.policy_cited)]
    runs = [_run(), _run(bank_amount=150000.0), _run(exception_code="fee"), _run(matched_total=1010.0)]
    for source, fn in pairs:
        namespace: dict = {}
        exec(compile(source, "<online>", "exec"), {"__builtins__": __builtins__}, namespace)
        for run in runs:
            assert namespace["perform_eval"](run) == fn(run)
