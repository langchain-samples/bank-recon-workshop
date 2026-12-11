"""Tests never send traces. recon_agent's env loader turns tracing on with setdefault, so setting it off here,
before any test imports recon_agent, keeps tool calls out of the production project."""

import os

os.environ["LANGSMITH_TRACING"] = "false"
