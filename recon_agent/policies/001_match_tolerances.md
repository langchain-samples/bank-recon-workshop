---
policy_id: POL-TOL-001
title: Match tolerances
---
Synthetic example policy for the workshop. Not a real company's policy.

A bank line matches a ledger entry one to one (match_type "one_to_one", exception_code "none") only when:
- the vendor is the vendor the bank description refers to (bank descriptors are abbreviated; resolve them with the vendor master),
- the amounts are equal to the cent, and
- the dates are within 5 days of each other.

When an invoice reference appears in the bank description, it decides the match: prefer the entry with that
invoice_ref over an entry from another vendor with a closer amount or date. Never match a bank line to a
different vendor's entry because the amount is close or identical.

Any amount difference is an exception. Look up the policy for that exception (fees, FX, partial payments) before
deciding.
