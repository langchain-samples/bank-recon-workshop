---
policy_id: POL-MUL-007
title: One payment for several invoices
---
Synthetic example policy for the workshop. Not a real company's policy.

Vendors often settle several invoices with one batch payment ("BATCH" in the description, no single invoice
reference). When no single entry matches the amount:
- search the vendor's open ledger entries without an amount filter,
- find the set of open entries from that vendor whose amounts add up exactly to the bank amount,
- match all of them: match_ids lists every entry, match_type "one_to_many", exception_code "none".

Only combine entries from the vendor the bank description names, and only when the sum is exact to the cent.
Otherwise leave the line unmatched (POL-UNM-008). Approval follows POL-APR-003 on the bank amount.
