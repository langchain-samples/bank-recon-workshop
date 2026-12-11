"""Push evaluation datasets from the answer key. Idempotent: an up-to-date dataset is left alone, so its example
ids (and every experiment run against it) stay stable.
"""

import json

from recon_agent import data

GOLDEN = "bank-recon-golden"


def golden_examples() -> list[dict]:
    """One example per golden bank line; the split is its slice, so results can be compared by slice."""
    return [
        {
            "inputs": {"bank_line": c["bank_line"]},
            "outputs": {k: v for k, v in c["truth"].items() if k != "slice"},
            "metadata": {"slice": c["truth"]["slice"]},
            "split": c["truth"]["slice"],
        }
        for c in data.cases("golden")
    ]


def push(client, name: str, examples: list[dict], description: str) -> str:
    """Create the dataset, or recreate it if its examples differ from `examples`. Returns what happened."""
    def key(inputs: dict) -> str:
        return json.dumps(inputs, sort_keys=True)

    want = {key(ex["inputs"]): ex["outputs"] for ex in examples}
    if client.has_dataset(dataset_name=name):
        ds = client.read_dataset(dataset_name=name)
        have = {key(ex.inputs): ex.outputs for ex in client.list_examples(dataset_id=ds.id)}
        if have == want:
            return f"{name}: up to date ({len(have)} examples)"
        client.delete_dataset(dataset_id=ds.id)
    ds = client.create_dataset(name, description=description)
    client.create_examples(dataset_id=ds.id, examples=examples)
    return f"{name}: created ({len(examples)} examples)"


def push_golden(client) -> str:
    return push(client, GOLDEN, golden_examples(),
                "Bank reconciliation agent: 60 synthetic bank lines with the right answer, split by slice.")


REGRESSIONS = "bank-recon-regressions"


def ensure_regressions(client) -> str:
    """Create the (initially empty) regression set. The review queue adds the corrected runs to it."""
    if client.has_dataset(dataset_name=REGRESSIONS):
        ds = client.read_dataset(dataset_name=REGRESSIONS)
        return f"{REGRESSIONS}: exists ({ds.example_count or 0} examples)"
    client.create_dataset(REGRESSIONS, description=(
        "Bank reconciliation agent: production bank lines a reviewer corrected in the "
        "bank-recon-match-review queue. Outputs are the corrected decision."))
    return f"{REGRESSIONS}: created (empty)"


POLICY_RETRIEVAL = "bank-recon-policy-retrieval"
TRAJECTORY = "bank-recon-trajectory"
JUDGE_GOLDEN = "bank-recon-judge-golden"


def push_evals201(client) -> list[str]:
    from recon_agent import evals201

    return [
        push(client, POLICY_RETRIEVAL, evals201.policy_retrieval_examples(),
             "Single-step: what the agent asks search_policy, and the policy ids that must come back."),
        push(client, TRAJECTORY, evals201.trajectory_examples(),
             "Trajectory: 20 golden bank lines split by route (clean_match / exception / multi_invoice)."),
        push(client, JUDGE_GOLDEN, evals201.judge_golden_examples(),
             "Judge alignment: 30 frozen agent outputs with pass/fail labels for the policy_grounded judge."),
    ]
