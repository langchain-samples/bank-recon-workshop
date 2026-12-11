---
policy_id: POL-FEE-002
title: Bank fee handling
---
Synthetic example policy for the workshop. Not a real company's policy.

Wires often arrive short because the sending or intermediary bank deducted a fee. When a wire is lower than the
open invoice of the same vendor (same invoice reference) by $50.00 or less:
- match it to that invoice with match_type "partial" and exception_code "fee",
- state the fee amount in the reason,
- the remaining balance is written off to bank charges by the posting job; do not leave the line unmatched.

A shortfall above $50.00 is not a fee. Treat it as a partial payment (POL-PAR-006) or leave it unmatched (POL-UNM-008).
Fee matches follow the approval matrix (POL-APR-003).
