"""The session opener for the monitoring notebook: run "this morning's feed" and show it as a run report.

    feed = run_feed(client)                 # 6 bank lines, live, tagged "opener"
    display(HTML(render_report(client, feed)))

Matching is a batch job over the bank feed, so the opener is a run
report, not a chat. Traces are tagged "opener" so the seed/live monitoring numbers don't change.
"""

import html
import os
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from langsmith import Client

from recon_agent import config, data
from recon_agent import evaluators as ev
from recon_agent.agent import run_match

# From the live pool's lines 41-54, which the live traffic (first 40) never sends: exact, decoy, fee deducted on a
# $43.8k wire, no true match, duplicate, high value.
FEED_IDS = ["BL-L-043", "BL-L-042", "BL-L-053", "BL-L-041", "BL-L-049", "BL-L-054"]


def status(output: dict | None) -> str:
    if not output:
        return "error"
    if output["match_type"] == "none" or not output["match_ids"]:
        return "unmatched"
    if output["match_type"] == "partial" or output["needs_approval"] or output["exception_code"] != "none":
        return "review"
    return "posted"


def flags(output: dict | None) -> list[str]:
    """What the online code checks would say about this decision, in words."""
    if not output:
        return []
    run = {"outputs": output}
    found = []
    if ev.amounts_reconcile(run)["amounts_reconcile"] == 0:
        found.append(f"the matched amounts don't fit a {output['match_type']} / {output['exception_code']} decision")
    if ev.approval_policy(run)["approval_policy"] == 0:
        found.append("it needed a second approver and didn't ask for one")
    return found


def run_feed(client: Client, ids: list[str] = FEED_IDS, tag: str = "opener") -> dict:
    lines = [data.case_by_id(i)["bank_line"] for i in ids]

    def one(line):
        run_id = uuid4()
        try:
            out = run_match(line, langsmith_extra={"run_id": run_id, "tags": [tag], "metadata": {"bank_line_id": line["id"]}})
        except Exception:  # a failed line still shows in the report
            out = None
        return {"line": line, "output": out, "run_id": str(run_id)}

    start = time.time()
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(one, lines))
    client.flush()
    return {"rows": rows, "seconds": time.time() - start}


def _trace_url(client: Client, run_id: str) -> str:
    p = client.read_project(project_name=os.environ["LANGSMITH_PROJECT"])
    return f"{client._host_url}/o/{p.tenant_id}/projects/p/{p.id}/r/{run_id}?trace_id={run_id}"


LABELS = {"posted": "auto-posted", "review": "sent for review", "unmatched": "no match", "error": "error"}

# LangChain brand tokens. Dark is the default; the toggle switches to light.
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
.lc{--bg:#030710;--card:#0D1322;--line:rgba(255,255,255,.08);--text:#F2FAFF;--muted:rgba(255,255,255,.6);
--accent:#7FC8FF;--link:#7FC8FF;--track:#161F34;--posted:#E3FF8F;--review:#FBB0A5;--unmatched:#C78EAD;--error:#40668D;
font-family:Inter,system-ui,sans-serif;font-weight:300;color:var(--text);background:var(--bg);padding:28px;border-radius:12px;max-width:1040px;box-sizing:border-box}
.lc-t:checked+.lc{--bg:#F2FAFF;--card:#E5F4FF;--line:rgba(3,7,16,.1);--text:#030710;--muted:#161F34;--accent:#006DDD;--link:#006DDD;
--track:#CCE9FF;--posted:#6E8900;--review:#B27D75;--unmatched:#885270;--error:#40668D}
.lc-t{position:absolute;opacity:0;pointer-events:none}
.lc .mono{font-family:'IBM Plex Mono',ui-monospace,monospace;font-weight:400}
.lc .eyebrow{font-family:'IBM Plex Mono',monospace;font-size:12px;color:var(--accent);letter-spacing:-.02em}
.lc h1{font-weight:300;font-size:30px;letter-spacing:-.02em;line-height:1.1;margin:8px 0 20px}
.lc h2{font-family:'IBM Plex Mono',monospace;font-weight:400;font-size:14px;margin:0;padding:16px 20px}
.lc .card{background:var(--card);border:1px solid var(--line);border-radius:10px}
.lc .row{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center;padding:12px 20px;border-top:1px solid var(--line)}
.lc .dot{width:9px;height:9px;border-radius:99px;flex:0 0 auto}
.lc .muted{color:var(--muted);font-size:12px}
.lc a{color:var(--link);text-decoration:none;font-family:'IBM Plex Mono',monospace;font-size:13px}
.lc a:hover{text-decoration:underline}
.lc .toggle{font-family:'IBM Plex Mono',monospace;font-size:12px;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:8px 12px;cursor:pointer}
"""


def render_report(client: Client, feed: dict) -> str:
    rows = feed["rows"]
    counts = {k: sum(status(r["output"]) == k for r in rows) for k in LABELS}
    n = len(rows)
    esc = html.escape
    uid = uuid4().hex[:8]  # several reports can sit in one notebook

    items = []
    for r in rows:
        line, out = r["line"], r["output"]
        st = status(out)
        if out and out["match_ids"]:
            result = f"{out['match_type'].replace('_', ' ')} {', '.join(out['match_ids'])} · {', '.join(out['matched_vendors'])}"
        else:
            result = f"No match ({out['exception_code']})" if out else "Run failed"
        items.append(
            f"""<div class="row"><span class="dot" style="background:var(--{st})"></span>
<div style="flex:1 1 240px"><div class="mono" style="font-size:13px">{esc(line['description'])}</div><div class="muted mono">{line['id']} · {line['date']}</div></div>
<div class="mono" style="flex:0 0 120px;text-align:right;font-size:14px">${line['amount']:,.2f}</div>
<div style="flex:1 1 220px;font-size:14px">{esc(result)}<div class="muted mono">{LABELS[st]}</div></div>
<a href="{_trace_url(client, r['run_id'])}" target="_blank">Trace ↗</a></div>"""
        )

    flagged = [(r, flags(r["output"])) for r in rows if flags(r["output"])]
    if flagged:
        r, why = flagged[0]
        unseen = f"{r['line']['description']} (${r['line']['amount']:,.2f}): {why[0]}."
    else:
        unseen = "Every line looks fine here. Yesterday's traffic tells a different story."
    bar = "".join(f'<div style="width:{100 * counts[k] / n:.1f}%;background:var(--{k})"></div>' for k in LABELS if counts[k])
    legend = "".join(
        f'<span class="mono" style="font-size:13px"><span class="dot" style="display:inline-block;background:var(--{k});margin-right:6px"></span>{counts[k]} {LABELS[k]}</span>'
        for k in ("posted", "review", "unmatched")
    )
    return f"""<style>{CSS}</style>
<input type="checkbox" id="lc-{uid}" class="lc-t"><div class="lc">
<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap">
<div class="eyebrow">bank reconciliation · run report · this morning's bank feed</div>
<label for="lc-{uid}" class="toggle">Light / dark</label></div>
<h1>{n} lines reconciled in {feed['seconds']:.0f}s · {counts['error']} errors</h1>
<div class="card" style="padding:16px 20px;margin-bottom:16px">
<div style="display:flex;height:8px;border-radius:99px;overflow:hidden;background:var(--track)">{bar}</div>
<div style="display:flex;flex-wrap:wrap;gap:22px;margin-top:12px">{legend}<span class="muted mono" style="font-size:13px">agent v{config.APP_VERSION} · {config.MODEL}</span></div></div>
<div class="card" style="margin-bottom:16px"><h2>Lines from this run</h2>{''.join(items)}</div>
<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px">
<div class="card" style="padding:16px 20px"><div class="muted mono">What the dashboard says</div><div style="margin-top:8px;font-size:15px">0 errors, normal latency, controllers happy.</div></div>
<div class="card" style="padding:16px 20px;border-color:var(--accent)"><div class="mono" style="font-size:12px;color:var(--accent)">What nobody looked at</div><div style="margin-top:8px;font-size:15px">{esc(unseen)}</div></div>
</div></div>"""
