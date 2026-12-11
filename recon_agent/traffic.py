"""Send bank lines through the agent as production traffic, from a notebook cell (no terminal step).

Each trace gets its batch's tag and the bank line id in metadata. About a third get a controller's thumbs rating
(`controller_rating`), the way people really rate: mostly thumbs-up, whether or not the match is right. The right
answers go only to runs/<tag>.jsonl (gitignored) for checking the demo, never to LangSmith.
"""

import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from recon_agent import data, monitoring
from recon_agent.agent import run_match
from recon_agent.env import ROOT

RUNS_DIR = ROOT / "runs"


def send(client, pool: str, n: int | None = None, tag: str | None = None, workers: int = 8) -> dict:
    """Run the first `n` lines of a pool ("seed" or "live") through the production agent (baseline config)."""
    tag = tag or pool
    project_id = monitoring.project_id(client, os.environ["LANGSMITH_PROJECT"])
    rng = random.Random(7)
    ratings = [rng.random() for _ in range(2 * len(data.cases(pool)))]  # fixed per line, independent of thread order

    def one(i_case):
        i, case = i_case
        line, run_id = case["bank_line"], uuid4()
        try:
            output = run_match(line, langsmith_extra={"run_id": run_id, "tags": [tag],
                                                      "metadata": {"bank_line_id": line["id"]}})
            error = None
        except Exception as exc:  # a failed run is still a production trace; keep going
            output, error = None, f"{type(exc).__name__}: {exc}"[:300]
        if ratings[2 * i] < 0.35:  # about a third get rated, almost all thumbs-up
            client.create_feedback(run_id, key="controller_rating", session_id=project_id,
                                   score=0 if error or ratings[2 * i + 1] < 0.05 else 1)
        return {"bank_line": line, "truth": case["truth"], "output": output, "error": error, "run_id": str(run_id)}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, enumerate(data.cases(pool, n))))
    client.flush()
    RUNS_DIR.mkdir(exist_ok=True)
    (RUNS_DIR / f"v2-{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    return {"sent": len(results), "errors": sum(r["error"] is not None for r in results)}


def load(tag: str) -> list[dict]:
    path = RUNS_DIR / f"v2-{tag}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
