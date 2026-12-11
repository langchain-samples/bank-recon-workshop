# Bank Reconciliation Agent: LangSmith Monitoring and Evaluation Workshop

Three notebooks that take one agent through monitoring, governance and evaluation in LangSmith. The agent
matches bank statement lines to ledger entries, following a set of example reconciliation policies. All data is
synthetic.

| Notebook | What it covers | Run time |
|---|---|---|
| `01_monitoring_and_governance` | Online evaluators (code checks and an LLM judge), automations, annotation queues, live traffic | ~15 min |
| `02_evals_101` | Golden dataset, offline evaluators, comparing a baseline and an improved agent | ~6 min |
| `03_evals_201` | Retrieval and trajectory evaluation, aligning an LLM judge with human labels | ~15 min |

The notebooks are saved with outputs from a previous run, so you can read through them before running anything.
Links into LangSmith were removed from those outputs; when you run a cell, it links to your own workspace.

## What you need

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- A LangSmith API key for the workspace you want to use
- Model access, one of:
  - **LangSmith LLM Gateway (default):** add an `OPENAI_API_KEY` secret to the workspace
    (Settings → Secrets). Model calls then use your LangSmith key. A `424` error means the secret is missing.
  - **OpenAI directly:** set `MODEL_BASE_URL=https://api.openai.com/v1` and `MODEL_API_KEY` in `.env`.

Notebook 01's LLM judge runs inside LangSmith, so it needs the workspace `OPENAI_API_KEY` secret in either case.

The default model is `gpt-5.6-luna`; set `RECON_MODEL` to use another OpenAI model.

## Setup

```bash
uv sync
cp .env.example .env   # then fill in LANGSMITH_API_KEY (and the model settings if not using the gateway)
uv run pytest          # optional: offline tests, no traces sent
uv run jupyter lab
```

Open the notebooks from the `notebooks/` folder. Run them in order: 02 builds the datasets and prompts that 03
uses.

## What gets created in your workspace

Everything is prefixed `bank-recon-`: the tracing project `bank-recon-prod`, datasets, prompts, two annotation
queues, and the evaluators and automations on that project.

- Each notebook's **Prep** cell resets what that notebook creates. Set `FULL_RESET = True` there to also delete
  its datasets and prompts.
- To empty the tracing project too (takes about 5 minutes; run it before a session, not right before notebook 01):

  ```bash
  uv run python -m recon_agent.reset
  ```

## Layout

```
notebooks/      the three notebooks (.ipynb) and their plain-Python sources (.py, jupytext)
recon_agent/    the agent, tools, evaluators, monitoring setup, and synthetic data
  policies/     the example reconciliation policies the agent searches
  config.py     model, tolerances and approval thresholds
tests/          offline tests
```

The `.py` files next to each notebook are the same notebooks in plain text (jupytext percent format). Edit
either one; to rebuild the `.ipynb` from the `.py` and keep its outputs:

```bash
uv run jupytext --update --to notebook --output notebooks/<name>.ipynb notebooks/<name>.py
```
