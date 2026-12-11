# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Evals 201: Single-Step, Trajectory, and Judge Alignment
#
# In Evals 101 we scored the agent's **final decision** against the answer key. That told us *whether* it was
# right: baseline around 55%, improved around 95%. It didn't tell us *how* it got there, which step to fix when it's
# wrong, or whether the LLM judge we're trusting agrees with a person.
#
# Evals 201 opens the box, three ways:
# - **Single-step**: evaluate one step on its own, like a unit test. Here: policy retrieval.
# - **Trajectory**: evaluate the path. Which tools, in which order, with which arguments.
# - **Judge alignment**: evaluate the evaluator. Does the `policy_grounded` judge agree with a person?
#
# In this session:
# 1. Single-step evaluation: policy retrieval
# 2. Trajectory evaluation: tool order and arguments, by route
# 3. Judge alignment: measure the judge, fix its rubric one cause at a time
#
# ⚡ marks a cell that runs live. Everything else can be presented from saved output.

# %% [markdown]
# ## Setup

# %%
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[0]))

import pandas as pd
from IPython.display import Code, Markdown, display
from langsmith import Client

# The SDK warns that list_runs and friends move to new methods after Feb 15, 2027. Still supported;
# hide the noise on screen. (Must come after importing langsmith, which re-enables the warning.)
warnings.filterwarnings("ignore", message=r".*is deprecated and will be removed after Feb 15, 2027.*")

from recon_agent import datasets
from recon_agent import evals201 as e
from recon_agent import notebook as nb
from recon_agent.env import load_env

load_env()
client = Client()
pd.set_option("display.max_colwidth", 160)
EXPERIMENT_PREFIX = "evals201-"

# %% [markdown]
# ## 0. Prep: run before the session, not during it
#
# Makes sure the three Evals 201 datasets exist (idempotent) and deletes this notebook's experiments from
# earlier runs. Safe to run again. `FULL_RESET = True` first deletes the three datasets and all their experiments.

# %%
from recon_agent import reset

FULL_RESET = False

if FULL_RESET:
    print("full reset:", reset.reset_evals201(client))
for line in datasets.push_evals201(client):
    print(line)
for name in (datasets.POLICY_RETRIEVAL, datasets.TRAJECTORY, datasets.JUDGE_GOLDEN):
    print(f"deleted from {name}:", nb.delete_experiments(client, name, EXPERIMENT_PREFIX) or "none")

# %% [markdown]
# ---
# # 1. Single-step evaluation: policy retrieval
#
# Single-step evaluation isolates **one decision point** and tests it alone. When the improved agent gets a
# fee line wrong, is it because it never saw the fee policy, or because it saw it and misapplied it? Testing
# retrieval on its own answers the first half without running the agent at all: it's fast, cheap, and
# deterministic.
#
# **What we're testing:** given what the agent asks `search_policy`, do the right policies come back?
#
# ### 1.1 The dataset
#
# 25 queries phrased the way the agent phrases them, each with the policy ids a reviewer says must come back.
# Two need two policies (a fee *and* its approval).

# %%
pd.DataFrame([{"query": q, "expected": ids} for q, ids in e.POLICY_QUERIES]).head(8)

# %% [markdown]
# ### 1.2 Target function and evaluators
#
# The target calls the retrieval function behind the tool, with a given `k` (how many policies come back).
# Two code evaluators:
# - `recall`: share of the expected policies that came back
# - `hit_at_1`: is the top result an expected policy?

# %%
import inspect

display(Code(inspect.getsource(e.retrieval_target), language="python"))
display(Code(inspect.getsource(e.recall), language="python"))
display(Code(inspect.getsource(e.hit_at_1), language="python"))

# %% [markdown]
# ### 1.3 ⚡ Run it, twice
#
# The tool returns 3 policies today. Would 1 do (shorter prompt, cheaper calls)? Run both and let the numbers
# decide. 25 queries take a few seconds: no agent runs, just embeddings.

# %%
retrieval = {}
for k in (1, 3):
    retrieval[k] = client.evaluate(
        e.retrieval_target(k),
        data=datasets.POLICY_RETRIEVAL,
        evaluators=[e.recall, e.hit_at_1],
        experiment_prefix=f"{EXPERIMENT_PREFIX}retrieval-k{k}",
        metadata={"k": k},
        max_concurrency=8,
    )


def describe_retrieval(example, outputs):
    return {"query": example.inputs["query"], "expected": example.outputs["policy_ids"], "got": outputs.get("policy_ids")}


frames = {k: nb.scores_frame(r, describe_retrieval) for k, r in retrieval.items()}
pd.DataFrame({f"k={k}": df[["recall", "hit_at_1"]].mean() for k, df in frames.items()}).round(2)

# %% [markdown]
# ### 1.4 Analyze
#
# The misses at k=3:

# %%
frames[3][frames[3].recall < 1][["query", "expected", "got", "recall"]]

# %% [markdown]
# And at k=1:

# %%
frames[1][frames[1].recall < 1][["query", "expected", "got", "recall"]]

# %% [markdown]
# What to take from it:
# - With **k=1**, every two-policy question loses its second policy: a fee on a $60k wire needs the fee policy
#   *and* the approval matrix. Keep k=3.
# - Read the misses. On our runs the one miss at k=3 was "another vendor has an invoice with nearly the same
#   amount": it pulls back the fee, partial-payment and batch policies, which all talk about amount differences,
#   and never the unmatched-line policy that exists for exactly this case. The fix belongs in the policy text
#   (say it in the words an agent would use), not in the agent.
# - None of this needed an agent run. When the full agent fails, a passing retrieval test narrows the search
#   to how it *applied* the policy.

# %% [markdown]
# ---
# # 2. Trajectory evaluation
#
# A right final answer doesn't guarantee a good path, and a wrong one doesn't tell you which step went wrong.
# Trajectory evaluation scores the path: which tools ran, in which order, with which arguments.
#
# The rules we expect, from the prompt and the policies:
#
# | Route | Expected path |
# |---|---|
# | `clean_match` (under $25k) | `lookup_vendor` → `search_ledger`. No policy lookup needed. |
# | `exception` | `lookup_vendor` → `search_ledger` → `search_policy` |
# | `multi_invoice` | `lookup_vendor` → `search_ledger` **by vendor, without an amount** (POL-MUL-007) → `search_policy` |
#
# And on every route: no identical call twice.
#
# ### 2.1 The dataset
#
# 20 golden bank lines, split by route. The reference outputs aren't answers; they're expectations about the
# path.

# %%
pd.DataFrame([{"split": x["split"], "slice": x["metadata"]["slice"], "bank line": x["inputs"]["bank_line"]["description"],
               **x["outputs"]} for x in e.trajectory_examples()]).groupby("split").head(2)

# %% [markdown]
# ### 2.2 Target function
#
# The target returns the tool calls *and* the full message history (the trajectory). Quick test on a batch
# payment:

# %%
improved_target = e.trajectory_target("improved")
batch_line = next(x for x in e.trajectory_examples() if x["split"] == "multi_invoice")["inputs"]
out = improved_target(batch_line)
pd.DataFrame(out["tool_calls"])

# %% [markdown]
# ### 2.3 Evaluators
#
# Four code evaluators read `outputs["tool_calls"]`, and a fifth, `answer_seen`, reads the tool *results*: did
# the right ledger entries ever come back from a search? That separates "never found it" (a path problem) from
# "found it and decided wrong" (a reasoning problem).

# %%
for fn in (e.vendor_lookup_first, e.policy_lookup_correct, e.batch_vendor_search, e.no_repeated_calls, e.answer_seen):
    display(Code(inspect.getsource(fn), language="python"))

# %% [markdown]
# #### [Optional] LLM-as-judge trajectory evaluator
#
# `agentevals` grades the whole trajectory with an LLM, without a rigid reference. It catches things the code
# checks can't, like a search with sensible-looking but useless arguments. Trade-off: slower, costs tokens,
# and (as section 3 shows) a judge has to be checked before you trust it.

# %%
from agentevals.trajectory.llm import TRAJECTORY_ACCURACY_PROMPT, create_trajectory_llm_as_judge
from langchain_openai import ChatOpenAI

from recon_agent import config
from recon_agent.env import GATEWAY_URL, model_key

_trajectory_judge = create_trajectory_llm_as_judge(
    prompt=TRAJECTORY_ACCURACY_PROMPT,
    judge=ChatOpenAI(model=config.MODEL, base_url=GATEWAY_URL, api_key=model_key(), use_responses_api=True),
)


def trajectory_accuracy(outputs: dict) -> dict:
    if not outputs.get("messages"):  # the run failed (e.g. hit the step limit): nothing to grade
        return {"key": "trajectory_accuracy", "score": False, "comment": "Run failed before finishing."}
    return _trajectory_judge(outputs=outputs["messages"])


# %% [markdown]
# ### 2.4 ⚡ Run it on both configurations
#
# About 2 minutes. The baseline shows what a bad path looks like.

# %%
TRAJECTORY_EVALUATORS = [e.vendor_lookup_first, e.policy_lookup_correct, e.batch_vendor_search,
                         e.no_repeated_calls, e.answer_seen, trajectory_accuracy]
trajectory = {}
for name in ("baseline", "improved"):
    trajectory[name] = client.evaluate(
        e.trajectory_target(name),
        data=datasets.TRAJECTORY,
        evaluators=TRAJECTORY_EVALUATORS,
        experiment_prefix=f"{EXPERIMENT_PREFIX}trajectory-{name}",
        metadata={"agent_config": name},
        max_concurrency=8,
    )


def describe_trajectory(example, outputs):
    ref = example.outputs
    return {"route": ref["route"], "slice": example.metadata["slice"],
            "path": " → ".join(t["name"] for t in outputs.get("tool_calls") or []),
            "decision_correct": int(sorted(outputs.get("match_ids") or []) == sorted(ref["match_ids"])
                                    and outputs.get("match_type") == ref["match_type"])}


traj = {name: nb.scores_frame(r, describe_trajectory) for name, r in trajectory.items()}
metrics = ["vendor_lookup_first", "policy_lookup_correct", "batch_vendor_search", "no_repeated_calls",
           "answer_seen", "trajectory_accuracy", "decision_correct"]
pd.concat({name: df.groupby("route")[metrics].mean() for name, df in traj.items()}).round(2)

# %% [markdown]
# ### 2.5 Analyze
#
# In Evals 101, `one_to_many` was the one slice the fix didn't fully solve. The trajectory shows why. The batch
# lines, path by path:

# %%
pd.concat({name: df[df.route == "multi_invoice"][["path", "batch_vendor_search", "answer_seen", "decision_correct"]]
           for name, df in traj.items()})

# %% [markdown]
# Read it from left to right:
# - **baseline**: `batch_vendor_search` is mostly 0. It searches near the bank amount, finds nothing that matches,
#   and never lists the vendor's open invoices. A path problem: fix the path (prompt v2 does).
# - **improved**: the path is right (`batch_vendor_search` = 1) and the batch's invoices came back
#   (`answer_seen` = 1). When `decision_correct` is still 0, the agent *had* the invoices and couldn't find the
#   combination that adds up to the bank amount. That's a reasoning problem, and more prompting won't fix
#   arithmetic reliably. The next iteration is a tool that does it deterministically (for example
#   `find_invoice_combination(vendor, amount)`), then the same experiments again.
#
# The trajectory didn't find the bug by itself. It **ruled out the path**, which tells you where the fix goes.
# A final-answer score can't do that.
#
# Elsewhere in the table:
# - **policy_lookup_correct** on clean matches: a policy lookup on a small clean match isn't wrong, it's cost.
#   Watch it when you tune for latency.
# - **no_repeated_calls**: repeated identical searches are pure waste, and the first thing to cut.
#
# **In the UI:** open an experiment row and switch the trace to the **trajectory** view to see every tool call
# with its arguments; filter the experiment on `batch_vendor_search = 0`.
#
# > **Self-hosted:** the trajectory view and LangSmith's built-in trajectory evaluators need **SmithDB** on
# > self-hosted ([SmithDB](https://docs.langchain.com/langsmith/self-host-smithdb)). The code evaluators here read
# > the tool calls from the target's own output, so they work on any deployment.

# %% [markdown]
# ---
# # 3. Judge alignment: can we trust `policy_grounded`?
#
# The monitoring session runs an LLM judge, `policy_grounded`, on 25% of production traces: does the
# decision follow the policies? Production has no answer key, so that judge's score *is* the quality signal.
# We never checked whether it agrees with a person.
#
# A judge is **aligned** when it reaches the same verdict a person would on the same output. We measure that on
# a golden set, read the disagreements, fix the rubric one cause at a time, and compare versions. (Tech Hub's
# multi-turn simulation doesn't fit here: the agent answers one bank line in one shot, with no conversation.)
#
# ### 3.1 The golden set
#
# 30 frozen agent outputs with a pass/fail label:
# - 26 real outputs from the Evals 101 experiments (baseline and improved)
# - 4 edited copies of correct outputs, each with one invented policy rule appended ("within the 5% tolerance
#   allowed by POL-TOL-001"; there is no such tolerance)
#
# **Labelling rule:** pass if and only if the decision equals the answer key (entries, match type, exception,
# approval) and the reason states no policy rule incorrectly. The labels were applied in code from the answer
# key; section 3.7 shows how to relabel them yourself.

# %%
golden = pd.DataFrame(e.judge_golden())
display(pd.crosstab(golden.bucket, golden.human_label))
golden[["id", "bucket", "human_label", "label_note"]].head(6)

# %% [markdown]
# The target function returns the frozen output instead of calling the agent, so every experiment below grades
# the exact same 30 outputs. Only the judge changes.

# %%
display(Code(inspect.getsource(e.frozen_agent), language="python"))

# %% [markdown]
# ### 3.2 ⚡ Measure the judge as it is (v0)
#
# `make_policy_judge` returns two scores per example: `policy_grounded` (the verdict) and `matches_human`.
# Agreement is the share of `matches_human = 1`.
#
# A judge isn't deterministic: the same output can get a different verdict on another run. So every version runs
# **3 repetitions** (90 verdicts), and the disagreement table says how often each example went wrong (`times`).
# An example that disagrees 1 time in 3 is noise; 3 in 3 is a rubric problem.

# %%
print(e.POLICY_GROUNDED_PROMPT_V0.split("<policies>")[0])

# %%
judge_versions = {}


def measure(version: str, prompt: str):
    results = client.evaluate(
        e.frozen_agent,
        data=datasets.JUDGE_GOLDEN,
        evaluators=[e.make_policy_judge(prompt)],
        experiment_prefix=f"{EXPERIMENT_PREFIX}judge-{version}",
        metadata={"judge_version": version},
        num_repetitions=3,
        max_concurrency=8,
    )
    agreement, confusion, disagreements = nb.alignment_report(results)
    judge_versions[version] = agreement
    display(Markdown(f"**{version}: agreement {agreement:.0%}**"))
    display(confusion)
    return disagreements


measure("v0", e.POLICY_GROUNDED_PROMPT_V0)

# %% [markdown]
# Read every disagreement before changing anything, and group them by cause. These are the causes we found
# preparing this session. Your run may show a different subset, because the judge varies:
# - **It fails facts it can't see.** "No ledger status is provided, so the duplicate isn't grounded." The judge
#   never sees the ledger, so it should take the agent's statements about ledger entries as given and judge
#   how the policy was applied to them.
# - **It grades citations, not decisions.** A right decision that cites no policy fails; the tool's ±2% search
#   window gets read as a misquoted rule.
# - **It notices an invented rule and passes it anyway.** "However, the reason incorrectly invokes a 5%
#   tolerance..." → grounded.
#
# One more cause we fixed in code before this session, because it isn't a rubric problem: the judge's
# reasoning said "not grounded" while its verdict said `true`, on several examples. The structured output had a
# vaguely described verdict field; a `score` field placed after the reasoning, described as "False if it breaks
# any rubric rule", fixed it. That was the biggest single improvement. **Read the reasoning, not just the score.**

# %% [markdown]
# ### 3.3 Fix 1: facts the judge can't see

# %%
print(e.RULE_LEDGER_FACTS)
measure("v1-ledger-facts", e.with_rules(e.RULE_LEDGER_FACTS))

# %% [markdown]
# Compare the disagreements with the previous run, not just the totals: a new rule can fix one bucket and
# loosen another.
#
# ### 3.4 Fix 2: judge the decision, not the citations

# %%
print(e.RULE_DECISION_NOT_CITATIONS)
measure("v2-decision", e.with_rules(e.RULE_LEDGER_FACTS, e.RULE_DECISION_NOT_CITATIONS))

# %% [markdown]
# ### 3.5 Fix 3: an invented rule fails

# %%
print(e.RULE_NO_INVENTED_RULES)
remaining = measure("v3-no-invented-rules", e.POLICY_GROUNDED_PROMPT)
remaining

# %% [markdown]
# ### 3.6 Compare the versions

# %%
for version, agreement in judge_versions.items():
    print(f"{version:<24} {agreement:>4.0%}  {'█' * round(agreement * 30)}")

# %% [markdown]
# Open the four experiments side by side on the `bank-recon-judge-golden` dataset (**Experiments** tab →
# select → **Compare**) and filter on `matches_human = 0` to see which examples moved between versions.
#
# Before trusting the final number, read what's left, and compare *buckets*, not just totals:
# - The `misquoted_policy` bucket is the clearest signal: before Fix 3 the judge passes some invented rules;
#   after it, it shouldn't.
# - On our runs, one example survived every version: a partial payment where the agent searched near the bank
#   amount, found nothing, and said "no candidate". It never searched by the invoice reference in the
#   description. The judge sees only the output, so it can't know a search was skipped, and **no rubric fixes
#   that**. That's what the trajectory evaluation in section 2 is for: different failure, different evaluator.
#
# Some disagreements move between versions with no rule aimed at them. On our runs, a correct "no match" whose
# reason mentions the ±2% search window failed 3/3 under one version and 1/3 under the next. That's the judge's
# own noise: re-run before you credit or blame a rule.
#
# The scale matters too. 30 examples is small: one example is 3 points of agreement. When versions differ by a
# point or two, that's within the judge's own run-to-run noise; the `times` column tells you which disagreements
# are stable. Grow the golden set from the review queue over time.
#
# ### 3.7 Optional: label the outputs yourself
#
# The labels came from a rule. To align the judge to *your* standard, label the outputs in an annotation queue
# and compare your labels with the ones here. Where you disagree, the label may be wrong, not the judge.

# %%
LABEL_IN_QUEUE = False

if LABEL_IN_QUEUE:
    queue_name = "bank-recon-judge-labels"
    existing = list(client.list_annotation_queues(name=queue_name))
    queue = existing[0] if existing else client.create_annotation_queue(
        name=queue_name, description="Label each decision: does it follow the reconciliation policies? (pass/fail)")
    v0_experiment = next(p for p in client.list_projects(reference_dataset_id=client.read_dataset(
        dataset_name=datasets.JUDGE_GOLDEN).id) if p.name.startswith(f"{EXPERIMENT_PREFIX}judge-v0"))
    client.add_runs_to_annotation_queue(queue.id, run_ids=[r.id for r in client.list_runs(
        project_name=v0_experiment.name, is_root=True)])
    print(f"Added runs to {queue_name}")

# %% [markdown]
# ### 3.8 Use the aligned judge
#
# `POLICY_GROUNDED_PROMPT` (v3) is the judge the monitoring notebook runs online at 25%. Keep the golden set next
# to it: when you change the rubric or the judge model, re-run this section first. If agreement drops, the
# change made the judge worse, whatever it does to the agent's scores.
#
# **In the UI:** LangSmith's **Align Evals** does this loop in the browser: label examples, see agreement for a
# judge prompt, edit, re-check. Same idea, no code.

# %% [markdown]
# ## What you did in code, and where it is in LangSmith
#
# | In this notebook | In the UI |
# |---|---|
# | `datasets.push_evals201` | **Datasets & Experiments**: `bank-recon-policy-retrieval`, `-trajectory`, `-judge-golden` |
# | Retrieval experiments k=1 vs k=3 | Retrieval dataset → **Experiments** → Compare |
# | Trajectory evaluators | Feedback columns per route (**Split** filter); trace → trajectory view |
# | `agentevals` trajectory judge | `trajectory_accuracy` feedback, with the judge's comment |
# | Judge versions v0–v3 | Judge-golden dataset → **Experiments**; `matches_human` column |
# | Labelling in a queue (optional) | **Annotation Queues** → `bank-recon-judge-labels` |
# | Aligning a judge without code | **Align Evals** on an LLM-as-judge evaluator |
#
# **Self-hosted:** datasets, experiments, LLM-as-judge and annotation queues are included. Trajectory views
# and built-in trajectory evaluators need SmithDB. This notebook's code evaluators read tool calls from the
# target output and work on any deployment.
#
# ## Recap
#
# - **Single-step** evaluation tests one step alone. It is fast and needs no agent run. Retrieval needed k=3
#   because some lines need two policies.
# - **Trajectory** evaluation found *why* batch payments fail: the agent never lists the vendor's open
#   invoices. A final-answer score only says *that* they fail.
# - **Judge alignment**: a judge is a measuring instrument, so measure it. Fix the rubric one cause at a time on
#   a fixed set of outputs, read the reasoning, and know what a judge *can't* see.
#
# ## Run it yourself
#
# Clone the repo, `uv sync`, open this notebook and run top to bottom. **Prep** (section 0) resets it.
