---
policy_id: POL-APR-003
title: Tiered approval matrix
---
Synthetic example policy for the workshop. Not a real company's policy.

A second person must approve some matches before they post. Set needs_approval = true when:

| Bank amount | Clean match (exception_code "none") | Match with a fee, FX or partial payment exception |
|---|---|---|
| under $25,000 | no approval | no approval |
| $25,000 to $99,999.99 | no approval | approval |
| $100,000 and above | approval | approval |

A clean match of $100,000 or more uses exception_code "needs_approval" (instead of "none") so it lands in the
approval queue. Unmatched lines (exception_code "no_match") never need approval; they go to the exceptions team.
Suspected duplicate payments always need approval (POL-DUP-005).
