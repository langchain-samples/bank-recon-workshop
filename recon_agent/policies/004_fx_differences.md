---
policy_id: POL-FX-004
title: Foreign exchange differences
---
Synthetic example policy for the workshop. Not a real company's policy.

Foreign-currency invoices are booked in USD at the invoice-date rate; the bank settles at the payment-date rate,
so the USD amounts differ. An international wire whose description shows the invoice's foreign currency amount
and invoice reference matches that invoice when:
- the foreign currency and foreign amount equal the ledger entry's currency and foreign_amount, and
- the USD difference is 2% of the ledger amount or less.

Record it as match_type "partial" with exception_code "fx" and state the USD difference in the reason; the
difference posts to realized FX gain/loss. A larger difference is not an FX difference: leave the line unmatched.
FX matches follow the approval matrix (POL-APR-003).
