# Triage Labels

The skills speak in terms of canonical triage roles. This file maps those roles to the actual
label strings used in this repo's issue tracker (Paperclip, project `volume-price-analysis`; formerly Linear team `pdemirdjian`, now retired).
Every Paperclip project shares one set of labels, so look for an existing one first and create a label only if the company doesn't have it.

## State roles

| Label in mattpocock/skills | Label in Paperclip | Meaning                                  |
| -------------------------- | ----------------- | ---------------------------------------- |
| `needs-triage`             | `needs-triage`    | Maintainer needs to evaluate this issue  |
| `needs-info`               | `needs-info`      | Waiting on reporter for more information |
| `ready-for-agent`          | `ready-for-agent` | Fully specified, ready for an AFK agent  |
| `ready-for-human`          | `ready-for-human` | Requires human implementation            |
| `wontfix`                  | `wontfix`         | Will not be actioned                     |

## Category roles

| Label in mattpocock/skills | Label in Paperclip | Meaning                    |
| -------------------------- | ------------------ | -------------------------- |
| `bug`                      | `bug`              | Something is broken        |
| `enhancement`              | `feature`          | New feature or improvement |

Paperclip also has an `improvement` label; it is for manual use only — triage never applies it.

When a skill mentions a role (e.g. "apply the AFK-ready triage label"), use the corresponding
label string from these tables.
