from recon_agent import data, evals201 as e


def _calls(*specs):
    return {"tool_calls": [{"name": n, "args": a} for n, a in specs]}


def test_retrieval_evaluators():
    ref = {"policy_ids": ["POL-FEE-002", "POL-APR-003"]}
    assert e.recall({"policy_ids": ["POL-FEE-002", "POL-TOL-001"]}, ref)["score"] == 0.5
    assert e.hit_at_1({"policy_ids": ["POL-APR-003"]}, ref)["score"] == 1
    assert e.hit_at_1({"policy_ids": []}, ref)["score"] == 0


def test_trajectory_evaluators():
    good = _calls(("lookup_vendor", {"description": "X"}), ("search_ledger", {"vendor": "Acme Corp"}),
                  ("search_policy", {"query": "batch"}))
    multi = {"expects_policy_lookup": True, "expects_vendor_search": True}
    clean = {"expects_policy_lookup": False, "expects_vendor_search": False}
    assert e.vendor_lookup_first(good)["score"] == 1
    assert e.vendor_lookup_first(_calls(("search_ledger", {}), ("lookup_vendor", {})))["score"] == 0
    assert e.policy_lookup_correct(good, multi)["score"] == 1
    assert e.policy_lookup_correct(good, clean)["score"] == 0
    assert e.batch_vendor_search(good, multi)["score"] == 1
    assert e.batch_vendor_search(_calls(("search_ledger", {"vendor": "A", "amount": 10.0})), multi)["score"] == 0
    assert e.batch_vendor_search(good, clean) == {"results": []}
    assert e.no_repeated_calls(_calls(("search_ledger", {"a": 1}), ("search_ledger", {"a": 1})))["score"] == 0


def test_datasets_have_the_planned_shape():
    assert len(e.policy_retrieval_examples()) == 25
    splits = [x["split"] for x in e.trajectory_examples()]
    assert len(splits) == 20 and set(splits) == {"clean_match", "exception", "multi_invoice"}


def test_judge_golden_labels_follow_the_rule():
    items = e.judge_golden()
    assert len(items) == 30 and 12 <= sum(i["human_label"] for i in items) <= 18
    for i in items:
        truth, out = data.case_by_id(i["bank_line"]["id"])["truth"], i["output"]
        same = (sorted(out["match_ids"]) == sorted(truth["match_ids"]) and out["match_type"] == truth["match_type"]
                and out["exception_code"] == truth["exception_code"] and out["needs_approval"] == truth["needs_approval"])
        misquoted = "5% tolerance" in out["reason"]
        assert i["human_label"] == (same and not misquoted), i["id"]


def test_answer_seen():
    ref = {"match_ids": ["L-0010", "L-0011"]}
    msgs = {"messages": [{"role": "tool", "content": "[{'id': 'L-0010'}, {'id': 'L-00119'}]"},
                         {"role": "tool", "content": '[{"id": "L-0011"}]'}]}
    assert e.answer_seen(msgs, ref)["score"] == 1
    assert e.answer_seen({"messages": msgs["messages"][:1]}, ref)["score"] == 0
    assert e.answer_seen(msgs, {"match_ids": []}) == {"results": []}


def test_trajectory_evaluators_score_a_failed_run_instead_of_crashing():
    ref = {"expects_policy_lookup": True, "expects_vendor_search": True, "match_ids": ["L-1"]}
    assert e.vendor_lookup_first({})["score"] == 0
    assert e.policy_lookup_correct({}, ref)["score"] == 0
    assert e.batch_vendor_search({}, ref)["score"] == 0
    assert e.answer_seen({}, ref)["score"] == 0
