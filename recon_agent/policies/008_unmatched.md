---
policy_id: POL-UNM-008
title: When to leave a line unmatched
---
Synthetic example policy for the workshop. Not a real company's policy.

Leave a bank line unmatched (match_ids = [], match_type "none", exception_code "no_match") when no open entry of
the vendor named in the bank description fits under POL-TOL-001, POL-FEE-002, POL-FX-004, POL-PAR-006 or
POL-MUL-007. In particular:
- an entry from a different vendor with a close or equal amount is not a match,
- an amount that is close but not equal, with no fee, FX or partial-payment explanation, is not a match.

An unmatched line is routed to the exceptions team. A forced wrong match is worse than no match: it posts cash
to the wrong invoice.
