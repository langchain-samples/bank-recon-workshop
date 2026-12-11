"""Small helpers so the notebooks stay short: turn experiment results into tables, link to the UI, and clean
up a notebook's own earlier experiments."""

import pandas as pd


def dataset_url(client, name: str) -> str:
    return client.read_dataset(dataset_name=name).url


def compare_url(client, dataset_name: str, *experiments) -> str:
    """The comparison view for these experiments (ExperimentResults or names)."""
    ids = [client.read_project(project_name=getattr(e, "experiment_name", e)).id for e in experiments]
    return f"{dataset_url(client, dataset_name)}/compare?selectedSessions={','.join(map(str, ids))}"


def results_frame(results) -> pd.DataFrame:
    """One row per example: the bank line, the slice, the agent's decision, the right answer and every score."""
    rows = []
    for row in results:
        ex, out = row["example"], row["run"].outputs or {}
        scores = {r.key: r.score for r in row["evaluation_results"]["results"]}
        rows.append({
            "bank_line": ex.inputs["bank_line"]["id"],
            "slice": (ex.metadata or {}).get("slice"),
            "description": ex.inputs["bank_line"]["description"],
            "amount": ex.inputs["bank_line"]["amount"],
            "got": f"{out.get('match_type')} / {out.get('exception_code')} {out.get('match_ids')}",
            "expected": f"{ex.outputs['match_type']} / {ex.outputs['exception_code']} {ex.outputs['match_ids']}",
            "reason": out.get("reason"),
            **scores,
        })
    return pd.DataFrame(rows)


def by_slice(frames: dict[str, pd.DataFrame], metric: str = "correct_match") -> pd.DataFrame:
    """Mean of one metric per slice, one column per experiment, with an overall row."""
    table = pd.DataFrame({name: df.groupby("slice")[metric].mean() for name, df in frames.items()})
    table.loc["ALL"] = {name: df[metric].mean() for name, df in frames.items()}
    return table.round(2)


def delete_experiments(client, dataset_name: str, prefix: str) -> list[str]:
    """Delete this dataset's experiments whose name starts with `prefix` (a notebook's own earlier runs)."""
    ds = client.read_dataset(dataset_name=dataset_name)
    gone = []
    for p in client.list_projects(reference_dataset_id=ds.id):
        if p.name.startswith(prefix):
            client.delete_project(project_id=p.id)
            gone.append(p.name)
    return gone


def scores_frame(results, describe) -> pd.DataFrame:
    """One row per example: `describe(example, outputs)` columns plus every score."""
    rows = []
    for row in results:
        scores = {r.key: r.score for r in row["evaluation_results"]["results"]}
        rows.append({**describe(row["example"], row["run"].outputs or {}), **scores})
    return pd.DataFrame(rows)


def alignment_report(results) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    """Agreement with the human labels over every verdict (all repetitions), a confusion matrix, and each example
    the judge disagreed on at least once: how often, and one of its reasonings."""
    rows = []
    for row in results:
        res = {r.key: r for r in row["evaluation_results"]["results"]}
        ex = row["example"]
        rows.append({"example": ex.inputs["example_id"], "bucket": ex.outputs["bucket"],
                     "human": bool(ex.outputs["human_label"]), "judge": bool(res["policy_grounded"].score),
                     "judge_reasoning": res["policy_grounded"].comment})
    df = pd.DataFrame(rows)
    df["disagrees"] = df.human != df.judge
    agreement = 1 - df.disagrees.mean()
    confusion = pd.crosstab(df.human.rename("human label"), df.judge.rename("judge verdict"))
    bad = df[df.disagrees]
    disagreements = (bad.groupby(["example", "bucket", "human"])
                     .agg(times=("disagrees", "size"), judge_reasoning=("judge_reasoning", "first"))
                     .reset_index().sort_values("times", ascending=False))
    disagreements["times"] = disagreements["times"].astype(str) + f"/{df.example.value_counts().max()}"
    return agreement, confusion, disagreements.reset_index(drop=True)


# ---- monitoring notebook (read-only: nothing below writes to LangSmith) ----

def project_url(client, project: str) -> str:
    p = client.read_project(project_name=project)
    return f"{client._host_url}/o/{p.tenant_id}/projects/p/{p.id}"


def root_runs(client, project: str, tag: str, days: float = 3, since=None) -> list:
    """Root agent runs with this tag from the last `days`, or only those that started after `since`."""
    from datetime import datetime, timedelta, timezone

    from recon_agent.monitoring import ROOT_RUN_NAME, project_id

    return list(client.list_runs(
        project_id=project_id(client, project), is_root=True,
        filter=f'and(eq(name, "{ROOT_RUN_NAME}"), has(tags, "{tag}"))',
        start_time=since or datetime.now(timezone.utc) - timedelta(days=days)))


def signals(client, project: str, tag: str = "seed") -> dict:
    """What a dashboard shows without evaluators: volume, errors, latency, tokens, thumbs."""
    import statistics

    runs = root_runs(client, project, tag)
    latencies = [(r.end_time - r.start_time).total_seconds() for r in runs if r.end_time]
    thumbs = [f.score for f in client.list_feedback(run_ids=[r.id for r in runs], feedback_key=["controller_rating"])] if runs else []
    return {
        "traces": len(runs),
        "error rate": f"{sum(r.error is not None for r in runs) / max(len(runs), 1):.0%}",
        "p50 latency (s)": round(statistics.median(latencies), 1) if latencies else None,
        "avg tokens / trace": round(statistics.mean([r.total_tokens or 0 for r in runs])) if runs else None,
        "controller 👍 rate": f"{sum(thumbs) / len(thumbs):.0%} of {len(thumbs)} ratings" if thumbs else "none",
    }


def is_right(record: dict) -> bool:
    """Right entries, match type and approval decision (the answer key; production never has it)."""
    out, truth = record["output"], record["truth"]
    return bool(out) and (sorted(out["match_ids"]) == sorted(truth["match_ids"])
                          and out["match_type"] == truth["match_type"]
                          and out["needs_approval"] == truth["needs_approval"])


def answer_key_report(tag: str = "seed") -> pd.DataFrame:
    """Per-slice right/wrong against the synthetic answer key."""
    from recon_agent import traffic

    df = pd.DataFrame([{"slice": r["truth"]["slice"], "right": is_right(r)} for r in traffic.load(tag)])
    if df.empty:
        return df
    table = df.groupby("slice").right.agg(lines="size", right="sum")
    table["wrong"] = table.lines - table.right
    return table.sort_values("wrong", ascending=False)


def caught_by_checks(tag: str = "seed") -> pd.DataFrame:
    """For each slice: how many lines were wrong, and how many lines each code check flagged, split into
    flags on wrong decisions (caught) and flags on right ones (false alarms)."""
    from recon_agent import traffic
    from recon_agent.monitoring import EVALUATOR_RULES

    rows = []
    for r in traffic.load(tag):  # an errored run counts as wrong; the checks score it 1 (nothing to judge)
        right = is_right(r)
        row = {"slice": r["truth"]["slice"], "wrong": int(not right)}
        for key, (_, fn) in EVALUATOR_RULES.items():
            flagged = fn({"outputs": r["output"]})[key] == 0
            row[f"{key} caught"] = int(flagged and not right)
            row[f"{key} false alarm"] = int(flagged and right)
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows).groupby("slice").sum()
    table.loc["ALL"] = table.sum()
    return table.sort_values("wrong", ascending=False)


def live_status(client, project: str, since=None) -> dict:
    """Live traces sent after `since`, what the evaluators flagged, and each queue's size."""
    from collections import Counter

    from recon_agent.monitoring import EVALUATOR_RULES, JUDGE_NAME, QUEUES

    runs = root_runs(client, project, "live", days=1, since=since)
    flagged, scored = Counter(), Counter()
    if runs:
        for f in client.list_feedback(run_ids=[r.id for r in runs], feedback_key=[*EVALUATOR_RULES, JUDGE_NAME]):
            scored[f.key] += 1
            flagged[f.key] += f.score == 0
    queues = {}
    for name in QUEUES:
        q = next(iter(client.list_annotation_queues(name=name)), None)
        queues[name] = len(list(client.list_runs_from_annotation_queue(q.id))) if q else 0
    return {"live traces": len(runs), "scored": dict(scored), "flagged": dict(flagged), "queue items": queues}


def wait_for_queues(client, project: str, since=None, timeout: float = 600, every: float = 20) -> dict:
    """Poll live_status until every live trace is scored and each queue holds every run its automation should
    route there (they arrive ~4-6 minutes after traffic, one automation cycle apart), or `timeout` passes."""
    import time

    from recon_agent.monitoring import QUEUE_RULES

    deadline = time.time() + timeout
    while True:
        status = live_status(client, project, since)
        caught_up = all(status["scored"].get(key, 0) >= status["live traces"]
                        and status["queue items"][queue] >= status["flagged"].get(key, 0)
                        for key, queue in QUEUE_RULES.values())
        if (status["live traces"] and caught_up) or time.time() > deadline:
            return status
        time.sleep(every)


def _app_url(client) -> str:
    return f"{client._host_url}/o/{client._get_tenant_id()}"


def trace_url(client, project: str, run_id: str) -> str:
    return f"{project_url(client, project)}/r/{run_id}?trace_id={run_id}"


def evaluator_links(client, project: str):
    """Links to the Evaluators page and to each evaluator attached to the project."""
    from IPython.display import Markdown

    from recon_agent.monitoring import EVALUATOR_RULES, JUDGE_NAME, list_rules, project_id

    app = _app_url(client)
    rules = {r["display_name"]: r for r in list_rules(client, project_id(client, project))}
    lines = [f"**[Evaluators page]({app}/evaluators)**: every evaluator in the workspace. Ours:", ""]
    for name in [*EVALUATOR_RULES, JUDGE_NAME]:
        rule = rules.get(name)
        if rule and rule.get("evaluator_id"):
            kind = "LLM-as-judge" if name == JUDGE_NAME else "code"
            lines.append(f"- [`{name}`]({app}/evaluators/{rule['evaluator_id']}): {kind}, "
                         f"{rule['sampling_rate']:.0%} of root runs")
    return Markdown("\n".join(lines))


def routing_links(client, project: str):
    """Links to the Automations page and to each annotation queue the automations fill."""
    from IPython.display import Markdown

    from recon_agent.monitoring import QUEUE_RULES

    app = _app_url(client)
    # The project page's Automations tab (?tab=2) lists the project's automations
    lines = [f"**[Automations]({project_url(client, project)}?tab=2)** on the `{project}` project:", ""]
    for name, (key, queue) in QUEUE_RULES.items():
        q = next(iter(client.list_annotation_queues(name=queue)), None)
        target = f"[`{queue}`]({app}/annotation-queues/{q.id})" if q else f"`{queue}` (not created yet)"
        lines.append(f"- `{name}`: when `{key}` = 0, add the run to {target}")
    return Markdown("\n".join(lines))


def flagged_trace(client, project: str, key: str, tag: str):
    """One run that the evaluator `key` scored 0 and the answer key says is wrong, with a link to its trace."""
    from IPython.display import Markdown

    from recon_agent import traffic

    records = {r["run_id"]: r for r in traffic.load(tag) if r["output"]}
    flagged = sorted((records[str(f.run_id)] for f in client.list_feedback(run_ids=list(records), feedback_key=[key])
                      if f.score == 0 and str(f.run_id) in records and not is_right(records[str(f.run_id)])),
                     key=lambda r: r["bank_line"]["id"])
    if not flagged:
        return Markdown(f"No wrong decision scored 0 by `{key}` yet.")
    r = flagged[0]
    line, out, truth = r["bank_line"], r["output"], r["truth"]
    row = lambda d: (f"| {', '.join(d['match_ids']) or 'none'} | {d['match_type']} | {d['exception_code']} "
                     f"| {d['needs_approval']} |")
    text = [f"**[Open this trace in LangSmith]({trace_url(client, project, r['run_id'])})**: `{line['id']}`, "
            f"{line['date']}, ${line['amount']:,.2f}, \"{line['description']}\"", "",
            "| | ledger entries | match type | exception | needs approval |", "|---|---|---|---|---|",
            "| **Agent** " + row(out), "| **Right answer** " + row(truth), "",
            f"Agent's reason: *{out['reason']}*"]
    reasoning = [f.value for f in client.list_feedback(run_ids=[r["run_id"]], feedback_key=["reasoning"])]
    if reasoning:
        text.append(f"\n`{key}` says: *{reasoning[0]}*")
    return Markdown("\n".join(text))


def queue_links(client):
    """Each annotation queue with how many runs it holds and a link to open it."""
    from IPython.display import Markdown

    from recon_agent.monitoring import QUEUES

    lines = []
    for name in QUEUES:
        q = next(iter(client.list_annotation_queues(name=name)), None)
        if q:
            n = len(list(client.list_runs_from_annotation_queue(q.id)))
            lines.append(f"- **[`{name}`]({_app_url(client)}/annotation-queues/{q.id})**: {n} runs to review")
        else:
            lines.append(f"- `{name}`: not created yet")
    return Markdown("\n".join(lines))
