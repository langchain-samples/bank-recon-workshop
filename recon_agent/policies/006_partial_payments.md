---
policy_id: POL-PAR-006
title: Partial payments
---
Synthetic example policy for the workshop. Not a real company's policy.

Customers and vendors sometimes pay part of an invoice. When a bank line carries an invoice reference but is
well below that open invoice's amount (more than a $50 fee could explain), search the ledger by invoice reference
or vendor rather than by amount, then:
- match it to the referenced open invoice with match_type "partial" and exception_code "partial_payment",
- state the paid amount and the open balance in the reason.

Partial payments follow the approval matrix (POL-APR-003), using the bank amount.
