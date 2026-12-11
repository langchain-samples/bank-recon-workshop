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
# # Monitoring & Governance for a Bank Reconciliation Agent
#
# The reconciliation agent went live yesterday. It reads a bank statement line, looks up the vendor, searches
# the ledger, and decides: match it, flag an exception, or leave it for a person. Nothing has errored. The
# controllers who looked at a few decisions gave them a thumbs-up.
#
# Some of those decisions are wrong, and nothing on the usual dashboard will tell you.
#
# **An online evaluator is a function that LangSmith runs on every new trace and that writes a score on it.**
# Production has no answer key, so an online evaluator checks only what it can verify from the run itself.
#
# In this session:
# 1. Meet the agent (this morning's bank feed, then one trace)
# 2. Yesterday's traffic, and the signals that miss the problem
# 3. Online evaluators: a function of one run
# 4. Route flagged runs to people (annotation queues)
# 5. Go live: watch traffic flow through evaluators into queues
# 6. Engine: from scattered failures to issues and fixes
# 7. Governance, briefly
#
# ⚡ marks a cell that runs live. Everything else can be presented from saved output.

# %% [markdown]
# ## Setup

# %%
import os
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[0]))

import pandas as pd
from IPython.display import HTML, Code, Markdown, display
from langsmith import Client

# The SDK warns that list_runs and friends move to new methods after Feb 15, 2027. Still supported;
# hide the noise on screen. (Must come after importing langsmith, which re-enables the warning.)
warnings.filterwarnings("ignore", message=r".*is deprecated and will be removed after Feb 15, 2027.*")

from recon_agent import config, data, monitoring, traffic
from recon_agent import notebook as nb
from recon_agent.env import load_env

load_env()
client = Client()
PROJECT = os.environ["LANGSMITH_PROJECT"]
monitoring.project_id(client, PROJECT)  # creates the project if it doesn't exist yet
display(Markdown(f"Project: [{PROJECT}]({nb.project_url(client, PROJECT)})"))

# %% [markdown]
# ## 0. Prep: run before the session, not during it
#
# Resets the demo: removes the evaluators, automations and queues from section 3, so you create them live.
# Then it sends "yesterday's" 145 bank lines if the project doesn't have them yet (about 3 minutes the first
# time; seconds after that). After a fresh seed, start an **Engine** scan on the project. It needs time before
# the session.
#
# `FULL_RESET = True` also deletes `bank-recon-regressions` (reviewers' corrections from earlier runs). It keeps
# the project and yesterday's traces: to empty the project, delete it in the UI and wait a few minutes before
# running this notebook (lookups can return the deleted project for a while).

# %%
from datetime import datetime, timezone

from recon_agent import prompts, reset

FULL_RESET = False

SESSION_START = datetime.now(timezone.utc)  # section 5 counts only live traffic sent after this
if FULL_RESET:
    print("full reset:", reset.reset_monitoring(client, PROJECT))
print("removed:", monitoring.teardown(client, PROJECT) or "nothing")
print("prompts:", prompts.push_prompts(client))  # the production agent pulls bank-recon-agent:v1
if len(nb.root_runs(client, PROJECT, "seed")) < sum(data.SEED_MIX.values()) or not traffic.load("seed"):
    print("sending yesterday's traffic:", traffic.send(client, "seed"))
print(f"yesterday's traffic: {len(nb.root_runs(client, PROJECT, 'seed'))} traces in {PROJECT}")

# %% [markdown]
# ## 1. Meet the agent
#
# We're not building it today; that's the evals sessions. What matters for monitoring is its shape: where
# code decides and where the model decides.
#
# ![Reconciliation agent](img/recon_agent.png)
#
# It's built the way your general-purpose agents are: the matching logic doesn't know it's looking at bank
# lines. Tolerances, the approval matrix, and the model live in one config. This is the version in production
# today (prompt v1, no policy tool); the evals sessions improve it.

# %%
pd.Series({
    "model": config.MODEL,
    "app_version": config.APP_VERSION,
    "production config": "baseline (prompt bank-recon-agent:v1, no policy tool)",
    "ledger search": f"amount ±{config.AMOUNT_TOLERANCE:.0%}, date ±{config.DATE_WINDOW_DAYS} days, vendor, invoice ref",
    "approval matrix (example)": f"≥ ${config.APPROVAL_ALWAYS:,} always; ≥ ${config.APPROVAL_IF_EXCEPTION:,} with a fee/FX/partial exception; duplicates always",
    "max agent steps": config.MAX_AGENT_STEPS,
}).to_frame("value")

# %% [markdown]
# ### ⚡ This morning's bank feed
# Nobody types bank lines into a chat. The bank sends a statement file, the agent reconciles every line, and
# people only see the exceptions. Run this morning's feed:

# %%
from recon_agent.report import render_report, run_feed

feed = run_feed(client)
HTML(render_report(client, feed))

# %% [markdown]
# Click a **Trace ↗** link. Start with a clean match, then the line in "What nobody looked at". Hold that
# thought.
#
# **In the trace:**
#
# | Look at | Why it matters for monitoring |
# |---|---|
# | The run tree: `reconciliation_agent` → model → `lookup_vendor` → `search_ledger` → model | Every decision is visible. When a match is wrong, you can see whether the search (code) or the choice (model) failed |
# | The root run's output: `match_ids`, `match_type`, `exception_code`, `needs_approval`, `bank_amount`, `matched_total` | The decision as data. This is what online evaluators read |
# | `tool_calls` in the output, and each tool's inputs and outputs | The evidence the model saw. An evaluator can read this too |
# | Metadata: `app_version`, `model`, `agent_config`, `bank_line_id` | Filter and compare: "only v2.0.0", "only this config" |
# | Latency and tokens per step | Cost and speed per bank line |

# %% [markdown]
# ## 2. Yesterday's traffic, and the signals that miss the problem
#
# 145 bank lines went through the agent yesterday (tag `seed`). Here's what a normal dashboard shows.

# %%
pd.Series(nb.signals(client, PROJECT, "seed")).to_frame("yesterday")

# %% [markdown]
# Everything looks healthy: almost no errors, steady latency, controllers happy.
#
# Because this data is synthetic, we happen to have the answer key. You never have this in production. That's
# the point of what comes next.

# %%
key = nb.answer_key_report("seed")
display(Markdown(f"**{key.wrong.sum()} of {key.lines.sum()} decisions ({key.wrong.sum() / key.lines.sum():.0%}) are wrong** "
                 "(wrong entries, wrong match type, or a wrong approval decision)."))
key

# %% [markdown]
# Silent failures have a 0% error rate. The agent returned valid, confident, well-formed answers, and a big
# share of them would corrupt the books or break a control. What the failures look like, by slice:
#
# | Slice | What goes wrong |
# |---|---|
# | `fee_deducted`, `fx` | It finds the right invoice, even names the fee or FX difference, and records it as `one_to_one` |
# | `duplicate` | It notices the invoice was already cleared, and matches it anyway: cash posted twice |
# | `one_to_many` | It matches one invoice of a batch and calls the gap a "fee" |
# | `no_true_match` | It forces a match onto a close amount |
# | `partial_payment` | It searches near the amount, finds nothing, and gives up |
# | `high_value` | A clean $100k+ match: right entry, posted without a second approver |
# | other approvals | It has no approval matrix, so it guesses |
#
# It also gets plenty right: clean matches, garbled vendor names, decoys (another vendor with the exact amount
# on the same day). Monitoring isn't about distrusting the agent; it's about knowing which decisions to check.

# %% [markdown]
# ## 3. Online evaluators: a function of one run
#
# No answer key, so ask: **what can I check from the run alone?**
#
# ### 3.1 `amounts_reconcile` (code, no model)
# The decision states a match type and an exception code; the run's output has the bank amount and the total
# of the matched entries. Those have to fit: `one_to_one` means equal amounts, a `fee` means a shortfall of
# $50 or less, an `fx` difference stays under 2%, a batch adds up exactly.

# %%
import inspect

from recon_agent import evaluators as ev

display(Code(inspect.getsource(ev.amounts_reconcile), language="python"))

# %% [markdown]
# ### 3.2 `approval_policy` (code): a governance rule as an evaluator
# A business policy becomes a score on every trace. This one is the tiered approval matrix (an example policy,
# not yours): $100k+ always, $25k+ when there's a fee/FX/partial exception, and every suspected duplicate.

# %%
display(Code(inspect.getsource(ev.approval_policy), language="python"))

# %% [markdown]
# ### 3.3 `policy_cited` (code): is every exception grounded in a policy?
# An auditor's question, as code: when the agent raises an exception, which policy says so?

# %%
display(Code(inspect.getsource(ev.policy_cited), language="python"))

# %% [markdown]
# ### What would these have caught yesterday?
# Rules only score traces that arrive after they're created, so yesterday's traffic was never scored. We run
# the same functions over it now and write the same feedback keys.

# %%
monitoring.score_existing(client, PROJECT, tag="seed")

# %%
caught = nb.caught_by_checks("seed")
caught

# %%
total = caught.loc["ALL"]
display(Markdown(
    f"Of **{total.wrong}** wrong decisions, `amounts_reconcile` caught **{total['amounts_reconcile caught']}** "
    f"with **{total['amounts_reconcile false alarm']}** false alarms, and `approval_policy` caught "
    f"**{total['approval_policy caught']}** with **{total['approval_policy false alarm']}**. "
    f"`policy_cited` flagged **{total['policy_cited caught'] + total['policy_cited false alarm']}** decisions, "
    f"right or wrong."))

# %% [markdown]
# One of the wrong decisions `amounts_reconcile` caught, with the trace to review:

# %%
nb.flagged_trace(client, PROJECT, "amounts_reconcile", "seed")

# %% [markdown]
# Read the table by column:
# - **`amounts_reconcile`** catches the fee and FX mistakes and most forced and batch matches, because those are
#   amount mistakes, with no false alarms. It's free, so it runs on 100% of traffic. It can't see a duplicate
#   (matching a cleared invoice of the right amount *adds up*) or a partial payment the agent gave up on.
# - **`approval_policy`** catches missing approvals, a control failure even when the match is right.
# - **`policy_cited`** flags nearly every exception, right or wrong. That's not noise; it's a finding: this agent
#   has no access to the policies, so nothing it decides is grounded in one. That's the fix in Evals 101.
#
# Notice what made these checks work: business rules. "A fee is $50 or less", "FX stays under 2%", the approval
# tiers. **Writing evaluators is writing down your team's rules.**
#
# ### 3.4 `policy_grounded` (LLM-as-judge)
# Code checks see amounts and fields. They can't read the reason: a duplicate that "adds up", or a partial
# payment the agent gave up on. A judge with the policies in its prompt can. It costs a model call per trace,
# so sample it. This is the judge we aligned with human labels in Evals 201 (agreement went from about 90% to
# about 95% across our runs).

# %%
Code(monitoring.judge_prompt_text().split("<policies>")[0], language="markdown")

# %% [markdown]
# The next ⚡ cell attaches this judge too: the prompt (with the policies inside it) plus an output schema go to
# the prompt hub (`bank-recon-policy-grounded`), an LLM evaluator uses it with `gpt-5.6-luna`, and a rule runs
# it on 25% of root runs with the workspace's stored OpenAI key.
#
# **In the UI** you'd do the same from project → **Evaluators** → **+ Evaluator** → **LLM-as-a-judge**: paste the
# prompt, map `{input}` / `{output}`, set the filter and 25% sampling.
#
# ### 3.5 Filters and sampling: what you pay for, and what you miss
#
# | Evaluator | Filter | Sampling | Why |
# |---|---|---|---|
# | `amounts_reconcile` | root runs | 100% | Free (code). Catch every one |
# | `approval_policy` | root runs | 100% | A policy check must see everything |
# | `policy_cited` | root runs | 100% | Free; a trend to chart, not a queue |
# | `policy_grounded` | root runs | 25% | A model call per trace. Enough to see the trend |

# %% [markdown]
# ### ⚡ Attach the evaluators, as code
# The three code functions (100% of traffic) and the LLM judge (25%), attached to the project so LangSmith runs
# them on every new trace. Along with them come two annotation queues and two automations (section 4). Running
# this twice changes nothing.

# %%
monitoring.setup(client, PROJECT)

# %% [markdown]
# **See them in LangSmith:** three code evaluators and `policy_grounded` as an LLM-as-a-judge evaluator. Open
# one to see the function or the prompt, its filter and sampling rate, and the runs it scored.

# %%
nb.evaluator_links(client, PROJECT)

# %% [markdown]
# ## 4. Route flagged runs to people
#
# A score on a trace is only useful if someone acts on it. Two automations send failures to the right reviewers:
#
# | Automation | When | Sends to | Who reviews |
# |---|---|---|---|
# | `route-amount-mismatch-to-review` | `amounts_reconcile` = 0 | `bank-recon-match-review` | Reconciliation analyst |
# | `route-missing-approval-to-approver` | `approval_policy` = 0 | `bank-recon-approval` | Second approver |
#
# `policy_cited` and `policy_grounded` aren't routed: they're trends to chart (section 5), not one-by-one work.
#
# **Reviewing one item:** **Annotation Queues** → `bank-recon-match-review` → read the bank line and what
# `search_ledger` returned in the trace → score it → correct the output (right ids, `match_type`,
# `exception_code`, `needs_approval`) → **Add to dataset** (`bank-recon-regressions`).
#
# That dataset is how production failures become offline test cases: Evals 101 runs every fix against it.
#
# `monitoring.setup` above already created both queues and both automations. See them in LangSmith:

# %%
nb.routing_links(client, PROJECT)

# %% [markdown]
# ## 5. ⚡ Go live
#
# The evaluators and automations from section 3 are attached now, so new traffic gets scored as it arrives.
# Send 40 new bank lines through the agent (under a minute). Open the traces in another tab first to watch them
# land:

# %%
Markdown(f"**[Traces in `{PROJECT}`]({nb.project_url(client, PROJECT)}?tab=0)**")

# %%
traffic.send(client, "live", n=40)

# %% [markdown]
# Then watch, in order: traces arrive → evaluator scores attach → queues fill. Scores and queue items take
# **about 4–5 minutes**, so move on to Engine and come back (section 5.1).

# %%
nb.live_status(client, PROJECT, since=SESSION_START)

# %% [markdown]
# **Monitoring tab** (project → **Monitor**): chart `amounts_reconcile`, `approval_policy` and `policy_cited` over
# time next to error rate and latency. An **alert** on "share of `amounts_reconcile` = 0 above 10% in 15
# minutes" pages someone before the month-end close does.

# %% [markdown]
# ## 6. Engine: from scattered failures to issues and fixes
#
# Evaluators tell you *that* a run is wrong. Engine reads the whole project and tells you *why*, grouped:
# issues with evidence traces, a severity, and a proposed fix.
#
# Engine scanned yesterday's traffic overnight. In the UI: project → **Engine**.
#
# | Step | What to look at |
# |---|---|
# | 1. The issue board | The issues, by severity. Expect patterns like "records bank fees and FX differences as exact matches", "matches invoices that were already cleared" and "doesn't apply the approval matrix" |
# | 2. Open one issue | Read 2–3 evidence traces. Is it real? |
# | 3. Triage | Fix now, watch, or dismiss |
# | 4. Proposed fix | What change, and what would prove it worked: the regression dataset from section 4, and Evals 101 |
#
# > **Self-hosted:** Engine is optional on self-hosted LangSmith. It needs sandboxes, an Engine license
# > entitlement, and Helm chart ≥ 0.16.0 ([Engine on self-hosted](https://docs.langchain.com/langsmith/engine-self-hosted)).
# > Everything else in this notebook is included in self-hosted.

# %% [markdown]
# ### 5.1 ⚡ Back to the queues
# This cell waits until every live trace is scored and both queues have caught up (up to 10 minutes), then shows
# what the live traffic did.

# %%
nb.wait_for_queues(client, PROJECT, since=SESSION_START)

# %% [markdown]
# The queues now hold the flagged live runs. Open `bank-recon-match-review` and review one item end to end:
# score it, correct it, **Add to dataset** → `bank-recon-regressions`.

# %%
nb.queue_links(client)

# %% [markdown]
# ### 5.2 One the LLM judge caught
# The judge scored a sample of the live traffic in LangSmith. Here's a wrong decision it failed, with its
# reasoning and the trace:

# %%
nb.flagged_trace(client, PROJECT, monitoring.JUDGE_NAME, "live")

# %% [markdown]
# ## 7. Governance, briefly
#
# - **The policy itself is monitored:** `approval_policy` turns a control into a score on 100% of traffic, with
#   a queue for the second approver. `policy_cited` asks an auditor's question on every exception.
# - **Audit logs:** who created or changed which evaluator, automation, or prompt.
# - **Sensitive data:** mask account numbers and PII in traces before they're stored.
# - **Gateway:** model access policies and spend limits in front of every model call. On self-hosted, the LLM
#   Gateway is optional (beta, Helm ≥ 0.17.1).
#
# Deeper dives on audit logging and gateway are for a later session.

# %% [markdown]
# ## What you did in code, and where it is in LangSmith
#
# | In this notebook | In the UI |
# |---|---|
# | `traffic.send` | Traces arrive from your application. Nothing to click |
# | `amounts_reconcile`, `approval_policy`, `policy_cited` via `monitoring.setup` | Project → **Evaluators** → Code evaluator |
# | `policy_grounded` (prompt `bank-recon-policy-grounded`) | Project → **Evaluators** → LLM-as-a-judge; **Prompts** |
# | Queues and automations via `monitoring.setup` | **Annotation Queues**; project → **Automations** |
# | `score_existing` | An evaluator with **Apply to past runs** |
# | Review → **Add to dataset** | **Datasets & Experiments** → `bank-recon-regressions` |
# | Engine | Project → **Engine** |
#
# ## Recap
#
# - A near-zero error rate and a high thumbs-up rate, while a large share of decisions were wrong.
# - Online evaluators check what's verifiable without an answer key. Code checks are free, so run them on
#   everything; sample the LLM judge, and align it with people first (Evals 201).
# - A governance policy can be an evaluator, with a queue for the human control.
# - Automations turn scores into work for the right reviewer, and reviewed items become regression tests for
#   the next version (Evals 101).
# - Engine turns many flagged traces into a few issues with evidence and a fix.
#
# ## Run it yourself
#
# Everything above runs from this notebook: clone the repo, `uv sync`, open it, and run top to bottom. To start
# over, run the **Prep** cell (section 0) again.
