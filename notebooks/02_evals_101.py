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
# # Evals 101: Baseline, Error Analysis, and Eval-Driven Development
#
# The reconciliation agent matches every line of the bank feed to the ledger. In the monitoring session we
# watched it in production, where there's no answer key. Today we build the answer key: 60 bank lines whose
# right answer we know, across the ten kinds of cases the agent sees. We score the agent on all of them,
# find out where and why it's wrong, fix it, and prove the fix with numbers instead of a few spot checks.
#
# **An offline evaluation runs your agent on a dataset with known answers and scores every output with
# evaluators.** One run is an *experiment*. Two experiments on the same dataset can be compared line by line.
#
# In this session:
# 1. Baseline
#    1. Curate representative examples
#    2. Create the dataset in LangSmith
#    3. The agent we're evaluating
#    4. Evaluators: code checks and an LLM-as-judge
#    5. Target function
#    6. Run the experiment
#    7. Error analysis
# 2. Eval-driven development
#    1. What the errors point at
#    2. The fix: policies as a tool, prompt v2
#    3. Quick demo on a line that failed
#    4. Re-run the same experiment
#    5. Compare experiments
#    6. The regression set from production
#
# ⚡ marks a cell that runs live. Everything else can be presented from saved output.

# %% [markdown]
# ## Setup

# %%
import inspect
import os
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

from recon_agent import config, data, datasets, prompts
from recon_agent import evaluators as ev
from recon_agent import notebook as nb
from recon_agent.env import load_env

load_env()
client = Client()
pd.set_option("display.max_colwidth", 120)
EXPERIMENT_PREFIX = "evals101-"

# %% [markdown]
# ## 0. Prep: run before the session, not during it
#
# Makes sure the prompts (`bank-recon-agent:v1`, `:v2`) and both datasets exist, and deletes this
# notebook's experiments from earlier runs so the comparison view starts clean. Safe to run again.
#
# `FULL_RESET = True` first deletes both datasets (with every experiment on them) and the agent prompt. It also
# deletes the regression set, so reviewers' corrections from the monitoring session go with it.

# %%
from recon_agent import reset

FULL_RESET = False

if FULL_RESET:
    print("full reset:", reset.reset_evals101(client))
print("prompts:", prompts.push_prompts(client))
print(datasets.push_golden(client))
print(datasets.ensure_regressions(client))
print("deleted earlier experiments:", nb.delete_experiments(client, datasets.GOLDEN, EXPERIMENT_PREFIX) or "none")

# %% [markdown]
# # Part 1: Baseline
#
# ## 1.1 Curate a set of representative examples
#
# A useful dataset covers the kinds of cases the agent sees, especially the ones that go wrong. Here that's
# ten slices: four easy ones (the same as in the monitoring session) and six where an accounting policy
# decides the answer. Each example has:
# - **inputs**: the bank line, exactly what the agent receives in production
# - **outputs**: the right answer (ledger ids, match type, exception code, approval)
# - **split**: its slice, so we can score each kind of case separately
#
# The data is synthetic and deterministic. In your own work the right answers come from your analysts:
# reviewed production runs, known-tricky cases, and the incidents you never want to see again.

# %%
one_per_slice = {c["truth"]["slice"]: c for c in reversed(data.cases("golden"))}
pd.DataFrame([
    {"slice": s, "bank line": f'{c["bank_line"]["description"]}  ${c["bank_line"]["amount"]:,.2f}',
     "right answer": f'{c["truth"]["match_type"]} / {c["truth"]["exception_code"]} {c["truth"]["match_ids"]}',
     "needs approval": c["truth"]["needs_approval"]}
    for s, c in ((s, one_per_slice[s]) for s in data.SLICES)
]).set_index("slice")

# %% [markdown]
# ## 1.2 Create the dataset in LangSmith
#
# The answer key becomes a LangSmith dataset: 60 examples, 6 per slice, one split per slice. The push is
# idempotent: an unchanged dataset is left alone, so experiments from different days stay comparable.

# %%
example = datasets.golden_examples()[0]
display(example)
display(Markdown(f"Dataset: [{datasets.GOLDEN}]({nb.dataset_url(client, datasets.GOLDEN)})"))

# %% [markdown]
# ## 1.3 The agent we're evaluating
#
# ![Reconciliation agent](img/recon_agent.png)
#
# We start with the **baseline** configuration: prompt v1 from the Prompt Hub, and no policy tool. It's what
# a team ships first: "find the matching ledger entry and explain why."

# %%
print(prompts.system_prompt("v1", client))

# %% [markdown]
# ⚡ Quick test on one clean line:

# %%
from recon_agent.agent import run_match

line = data.case_by_id("BL-G-004")["bank_line"]
out = run_match(line, config_name="baseline")
{k: out[k] for k in ("match_ids", "match_type", "exception_code", "needs_approval", "reason", "tool_calls")}

# %% [markdown]
# ## 1.4 Define our evaluators
#
# Evaluators are functions that score one output. When the answer is structured, most of them should be
# plain code: exact, free, and never wrong about what they check.
#
# | Evaluator | Kind | Question |
# |---|---|---|
# | `correct_match` | code | Same ledger entries and match type as the answer key? |
# | `exception_code_correct` | code | Same exception code? |
# | `approval_correct` | code | Same approval decision? |
# | `total_tool_calls` | code, no reference | How many tool calls did it take? (cost and efficiency) |
# | `reason_correct` | LLM-as-judge | Is the decision right, and does the reason support it? |

# %%
display(Code(inspect.getsource(ev.correct_match), language="python"))
display(Code(inspect.getsource(ev.total_tool_calls), language="python"))

# %% [markdown]
# ### The LLM-as-judge: `reason_correct`
#
# Code can't read the `reason`. A judge model can: it compares the agent's decision and reason with the
# reference decision, using a rubric. Same style as the Tech Hub correctness prompt.

# %%
print(ev.REASON_CORRECT_PROMPT)

# %% [markdown]
# ## 1.5 Target function
#
# The target function maps a dataset example's `inputs` to the agent's `outputs`. Here it just calls the
# production entrypoint, so we evaluate exactly what runs in production.

# %%
def baseline_target(inputs: dict) -> dict:
    return run_match(inputs["bank_line"], config_name="baseline")


# %% [markdown]
# Test the evaluators on one example before running all 60:

# %%
ex = next(client.list_examples(dataset_name=datasets.GOLDEN, splits=["fee_deducted"], limit=1))
out = baseline_target(ex.inputs)
pd.DataFrame([
    ev.correct_match(out, ex.outputs), ev.exception_code_correct(out, ex.outputs),
    ev.approval_correct(out, ex.outputs), ev.total_tool_calls(out),
    ev.reason_correct(ex.inputs, out, ex.outputs),
]).set_index("key")

# %% [markdown]
# ## 1.6 ⚡ Run the experiment on the full dataset
#
# `client.evaluate` runs the target on every example, scores every output, and records it all as one
# experiment. About 2 minutes.

# %%
EVALUATORS = [ev.correct_match, ev.exception_code_correct, ev.approval_correct, ev.total_tool_calls, ev.reason_correct]

baseline = client.evaluate(
    baseline_target,
    data=datasets.GOLDEN,
    evaluators=EVALUATORS,
    experiment_prefix=f"{EXPERIMENT_PREFIX}baseline",
    description="Baseline: prompt v1, no policy tool",
    metadata={"agent_config": "baseline", "prompt": "bank-recon-agent:v1", "app_version": config.APP_VERSION},
    max_concurrency=8,
)
baseline_df = nb.results_frame(baseline)
baseline_df[["correct_match", "exception_code_correct", "approval_correct", "reason_correct", "total_tool_calls"]].mean().round(2)

# %% [markdown]
# ## 1.7 Error analysis
#
# An average hides where the agent fails. Break it down by split:

# %%
nb.by_slice({"baseline": baseline_df})

# %% [markdown]
# Perfect on clean matches, poor wherever a policy decides the answer. The failing lines:

# %%
baseline_df.loc[baseline_df.correct_match == 0, ["slice", "description", "got", "expected", "reason"]]

# %% [markdown]
# **In the UI** (open the experiment from the link printed above):
# - **Split** filter: pick `fee_deducted`, `fx`, `duplicate` one at a time and read the failures together.
# - Filter on feedback `correct_match = 0`, open a row, and read the trace: which searches it ran and what it saw.
# - The `reason_correct` comment says in words what went wrong; this is where you start the error analysis.
#
# What the failures have in common, by slice (what we saw when preparing this session):
# - **fee_deducted / fx**: it finds the right invoice and even *names* the fee or FX difference, then records
#   it as `one_to_one`. The policy says a short wire is `partial`, so the posting job writes off the difference.
# - **duplicate**: it notices the invoice was already cleared, says "duplicate", and matches it anyway. Cash
#   gets posted twice.
# - **one_to_many**: it matches one of the batch's invoices and calls the gap a "fee". It never looks for a
#   set of the vendor's open invoices that adds up.
# - **no_true_match**: it forces a match onto a close amount and calls that gap a "fee" too.
# - **partial_payment**: it searches near the bank amount, finds nothing, and gives up.
# - **approvals**: it has no approval matrix, so it guesses.
#
# Occasionally a line errors with "Recursion limit reached": the agent kept searching until it hit the step
# cap (`MAX_AGENT_STEPS`). That's the guardrail working; the error is recorded in the experiment and scores 0.
#
# Every one of these is a missing *policy*, not a missing capability: the agent finds the right entries and
# can't classify them.

# %% [markdown]
# # Part 2: Eval-driven development
#
# ## 2.1 What the errors point at
#
# The agent can find the right entries. It doesn't know the rules for classifying them. Those rules exist:
# the finance team's reconciliation policies. So the fix is to give the agent the policies and tell it to
# apply and cite them, instead of piling special cases into the prompt.
#
# ## 2.2 The fix: policies as a tool, prompt v2
#
# - **`search_policy`**: a retrieval tool over eight policy documents (fees, FX, approvals, duplicates,
#   partial payments, batch payments, tolerances, unmatched lines). Synthetic examples.
# - **Prompt v2** in the hub: look up the policy whenever a line isn't a clean match, apply it, cite it.

# %%
import difflib

v1, v2 = prompts.system_prompt("v1", client), prompts.system_prompt("v2", client)
print("\n".join(difflib.unified_diff(v1.splitlines(), v2.splitlines(), "v1", "v2", lineterm="")))

# %%
from recon_agent.tools import search_policy

[(p["policy_id"], p["title"]) for p in search_policy.invoke({"query": "wire arrived $35 short of the invoice"})]

# %% [markdown]
# ## 2.3 ⚡ Quick demo on a line that failed
#
# Take a line the baseline got wrong and run it through the **improved** configuration:

# %%
failed = baseline_df[(baseline_df.correct_match == 0) & baseline_df.slice.isin(["fee_deducted", "fx", "duplicate"])]
line = data.case_by_id(failed.iloc[0].bank_line)["bank_line"]
before = baseline_df.set_index("bank_line").loc[line["id"]]
after = run_match(line, config_name="improved")
display(Markdown(f"**{line['description']}** ${line['amount']:,.2f}  \n"
                 f"expected: `{before.expected}`  \nbaseline: `{before.got}`  \n"
                 f"improved: `{after['match_type']} / {after['exception_code']} {after['match_ids']}`, "
                 f"cites {after['policy_ids_cited']}"))
print(after["reason"])
[t["name"] for t in after["tool_calls"]]

# %% [markdown]
# One line isn't evidence: the fix could break the clean matches. That's what the dataset is for.
#
# ## 2.4 ⚡ Re-run the same experiment
#
# Same dataset, same evaluators, new target.

# %%
def improved_target(inputs: dict) -> dict:
    return run_match(inputs["bank_line"], config_name="improved")


improved = client.evaluate(
    improved_target,
    data=datasets.GOLDEN,
    evaluators=EVALUATORS,
    experiment_prefix=f"{EXPERIMENT_PREFIX}improved",
    description="Improved: prompt v2 + search_policy",
    metadata={"agent_config": "improved", "prompt": "bank-recon-agent:v2", "app_version": config.APP_VERSION},
    max_concurrency=8,
)
improved_df = nb.results_frame(improved)

# %% [markdown]
# ## 2.5 Compare experiments

# %%
frames = {"baseline": baseline_df, "improved": improved_df}
metrics = ["correct_match", "exception_code_correct", "approval_correct", "reason_correct", "total_tool_calls"]
pd.DataFrame({name: df[metrics].mean() for name, df in frames.items()}).round(2)

# %%
nb.by_slice(frames)

# %%
display(Markdown(f"[Open the comparison in LangSmith]({nb.compare_url(client, datasets.GOLDEN, baseline, improved)})"))

# %% [markdown]
# **In the comparison view:**
# - Set **baseline** as the reference: improved rows are green, regressions red.
# - Filter to the rows that changed, and check the clean slices didn't regress.
# - Note the cost: `total_tool_calls` goes up because of the policy lookups. Evals 201 looks at those
#   trajectories: are the extra calls the right ones?
# - Not everything is fixed: `one_to_many` still misses some batches. The agent gives up before it finds the
#   set of invoices that adds up. The score tells you *that*; Evals 201's trajectory evaluation shows *why*.
#
# Run to run, an LLM agent varies. Before this workshop we ran each configuration 3 times: baseline
# 0.53–0.58, improved 0.95–1.00 on `correct_match`. The gap is far larger than the noise. For a smaller
# change, use `num_repetitions` in `client.evaluate` to measure it yourself.
#
# ## 2.6 The regression set from production
#
# The golden set is what we thought of in advance. Production finds the rest: in the monitoring session,
# reviewers corrected flagged runs in the `bank-recon-match-review` queue and added them to
# `bank-recon-regressions`. Every fix has to pass those too.

# %%
regressions = client.read_dataset(dataset_name=datasets.REGRESSIONS)
if regressions.example_count:
    reg = client.evaluate(
        improved_target,
        data=datasets.REGRESSIONS,
        evaluators=[ev.correct_match],
        experiment_prefix=f"{EXPERIMENT_PREFIX}regressions-improved",
        metadata={"agent_config": "improved"},
        max_concurrency=8,
    )
    display(nb.results_frame(reg)[["bank_line", "description", "got", "expected", "correct_match"]])
else:
    print(f"{datasets.REGRESSIONS} is empty: it fills when reviewers add corrected runs from the "
          "monitoring session's review queue. Run this cell again after that session.")

# %% [markdown]
# ## What you did in code, and where it is in LangSmith
#
# | In this notebook | In the UI |
# |---|---|
# | `datasets.push_golden` | **Datasets & Experiments** → `bank-recon-golden` (examples, splits) |
# | `prompts.push_prompts`, `system_prompt` | **Prompts** → `bank-recon-agent`, commits tagged `v1` / `v2` |
# | `client.evaluate(...)` | The dataset's **Experiments** tab: one row per experiment |
# | Code evaluators, `reason_correct` | Feedback columns on each experiment row; the judge's comment on hover |
# | `nb.by_slice` | Experiment view, **Split** filter |
# | Comparing `baseline` and `improved` | Select both experiments → **Compare** |
# | Regression set | `bank-recon-regressions`, filled from the review queue (**Add to dataset**) |
#
# **Self-hosted:** datasets, experiments, LLM-as-judge evaluators and the Prompt Hub are all included in
# self-hosted LangSmith. This notebook calls the model through the LangSmith LLM Gateway, which is optional
# (beta) on self-hosted; with your own provider key, only `ChatOpenAI(...)`'s base URL and key change.
#
# ## Recap
#
# - A dataset is your answer key: cover the kinds of cases, and split by them so you can see where it fails.
# - Structured outputs are best checked with code; use an LLM judge for what code can't read (the reason).
# - Error analysis by slice turned "56% correct" into one cause: the agent doesn't know the policies.
# - The fix was measured on the same dataset and evaluators: baseline vs improved, overall and by split,
#   including what it costs (more tool calls).
# - Production failures become regression examples, so they stay fixed.
#
# ## Run it yourself
#
# Clone the repo, `uv sync`, open this notebook and run top to bottom. **Prep** (section 0) resets it.
