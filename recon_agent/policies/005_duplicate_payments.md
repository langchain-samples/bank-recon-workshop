---
policy_id: POL-DUP-005
title: Duplicate payments
---
Synthetic example policy for the workshop. Not a real company's policy.

Ledger entries have a status. "cleared" means an earlier bank line already settled the invoice (cleared_by names
it). A bank line that pays an invoice that is already cleared, with the same invoice reference and amount, is a
suspected duplicate payment:
- do not match it: match_ids = [], match_type "none",
- exception_code "duplicate", needs_approval = true (treasury approves the recovery),
- name the cleared ledger entry and the earlier bank line in the reason.

Only open ledger entries can be matched.
