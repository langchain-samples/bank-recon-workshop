"""Full resets: return the LangSmith workspace to the state before a notebook ever ran. Each notebook's Prep cell calls
its reset only when FULL_RESET = True; by default Prep does a light reset that keeps datasets and seed traces.

Only touches what the notebooks create (bank-recon-* names).

The monitoring reset keeps the project and its seed traces on purpose: right after a project is deleted, LangSmith
lookups can return the deleted project for a while, so a notebook run straight after a delete writes feedback (and
could attach rules) to a project that no longer exists. To empty the project, run `reset_project` well before the
session (about 5 minutes):

    uv run python -m recon_agent.reset
"""

import time

from recon_agent import datasets, monitoring, prompts


def _delete_datasets(client, names) -> list[str]:
    gone = []
    for name in names:
        if client.has_dataset(dataset_name=name):
            client.delete_dataset(dataset_name=name)  # its experiments go with it
            gone.append(name)
    return gone


def reset_monitoring(client, project: str) -> list[str]:
    """Rules, queues, judge, and the regression set (reviewers' corrections). Keeps the project and seed traces."""
    return monitoring.teardown(client, project) + _delete_datasets(client, [datasets.REGRESSIONS])


def reset_evals101(client) -> list[str]:
    """The golden and regression datasets (with their experiments) and the agent prompt.
    The regression set holds reviewers' corrections: this deletes their work too."""
    removed = _delete_datasets(client, [datasets.GOLDEN, datasets.REGRESSIONS])
    if client.get_prompt(prompts.HUB_NAME):
        client.delete_prompt(prompts.HUB_NAME)
        removed.append(f"{prompts.HUB_NAME} prompt")
    return removed


def reset_evals201(client) -> list[str]:
    return _delete_datasets(client, [datasets.POLICY_RETRIEVAL, datasets.TRAJECTORY, datasets.JUDGE_GOLDEN])


def reset_project(client, project: str, settle_checks: int = 3, every: float = 20, timeout: float = 900) -> dict:
    """Empty the tracing project: full monitoring reset, delete the project, wait until LangSmith stops returning
    it (by name and by id), then send yesterday's traffic again so the notebook starts from a clean project."""
    from recon_agent import traffic

    removed = reset_monitoring(client, project)
    if client.has_project(project):
        old_id = str(client.read_project(project_name=project).id)
        client.delete_project(project_name=project)
        print(f"deleted {project}; waiting until LangSmith stops returning it...", flush=True)
        clean, deadline = 0, time.time() + timeout
        while clean < settle_checks:
            if time.time() > deadline:
                raise TimeoutError(f"{project} still resolves {timeout:.0f}s after delete; try again later")
            try:
                client.read_project(project_id=old_id)
                still_there = True
            except Exception:
                still_there = client.has_project(project)
            clean = 0 if still_there else clean + 1
            time.sleep(every)
    print("sending yesterday's traffic...", flush=True)
    return {"removed": removed, "seed": traffic.send(client, "seed")}


if __name__ == "__main__":
    import os

    from langsmith import Client

    from recon_agent.env import load_env

    load_env()
    print(reset_project(Client(), os.environ["LANGSMITH_PROJECT"]))
