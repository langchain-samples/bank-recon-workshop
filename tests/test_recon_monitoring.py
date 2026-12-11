import re

from recon_agent import data, monitoring
from recon_agent.report import FEED_IDS, status


def test_feed_lines_exist_and_skip_the_live_traffic():
    live_sent = {c["bank_line"]["id"] for c in data.cases("live", 40)}
    for i in FEED_IDS:
        assert data.case_by_id(i) is not None
        assert i not in live_sent


def test_judge_prompt_has_only_the_evaluator_variables():
    assert set(re.findall(r"\{(\w+)\}", monitoring.judge_prompt_text())) == {"input", "output"}


def test_status():
    base = {"match_ids": ["L-1"], "match_type": "one_to_one", "exception_code": "none", "needs_approval": False}
    assert status(base) == "posted"
    assert status({**base, "needs_approval": True}) == "review"
    assert status({**base, "match_type": "partial", "exception_code": "fee"}) == "review"
    assert status({**base, "match_type": "none", "match_ids": [], "exception_code": "no_match"}) == "unmatched"
    assert status(None) == "error"
