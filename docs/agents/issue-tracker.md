# Issue tracker: Paperclip

Issues and specs for this repo live in **Paperclip**, in the **volume-price-analysis** project (one Paperclip project per repo). GitHub Issues is not the tracker for this repo; do not use `gh issue`.

> **History:** this repo used to track work in Linear (team `PDE`), which is retired and kept read-only. Imported issues link back to their Linear original, and older `PDE-*` references in code comments, commits and docs still point there.

## Conventions

This guide covers only what is specific to this repo. For which Paperclip tool to use and the arguments it takes, follow the tool's own description. If no dedicated tool fits, look the operation up with `search_api` before calling it.

- **Project**: file every issue in the **volume-price-analysis** project. Other repos' issues share the same company, so keep only this project's results when searching.
- **Identifiers**: people use the key (e.g. `PET-12`); most tools take the issue's UUID, which search results include. A bare `#42` in an issue or conversation from before the move to Paperclip means Linear issue `PDE-42`. Now it means number 42 on GitHub: normally a PR, so look there first. If no PR has that number, check GitHub Issues, including closed ones (e.g. `#6`, the Renovate dependency dashboard). Always write a Paperclip issue with its key.
- **Filing without starting work**: create the issue in `backlog`. Otherwise it can start an agent straight away.
- **Labels**: every project shares one set of labels, so look for an existing one before creating any. State labels are `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human` and `wontfix`. Category labels are `bug`, `feature` (what `/triage` calls `enhancement`) and `improvement` (applied by hand, not by `/triage`). When the state changes, replace the state label and keep the issue's other labels.
- **Blocking**: use Paperclip dependencies, not a note in the description. Keep the existing blockers when you add one. Only a done blocker counts as resolved; a cancelled one keeps blocking until you remove or replace it.
- **Close**: set the issue to done. For wontfix, apply the `wontfix` label and set it to cancelled; for a duplicate, set it to cancelled and link the original. Say why in a comment or closing summary.

## Pull requests as a triage surface

**PRs as a request surface: no.** _(Set to `yes` if this repo treats external PRs as feature requests; `/triage` reads this flag.)_

PRs live on GitHub. When a PR implements a Paperclip issue, link the issue in the PR title or body.

## When a skill says "publish to the issue tracker"

Create a Paperclip issue in the volume-price-analysis project.

## When a skill says "fetch the relevant ticket"

Find the issue in the volume-price-analysis project, then read both its description and its comments.

## Wayfinding operations

Used by `/wayfinder`. The **map** is a single Paperclip issue with **child** issues as tickets.

- **Map**: a single top-level issue labelled `wayfinder:map`, holding the Notes / Decisions-so-far / Fog body.
- **Child ticket**: a sub-issue of the map, filed in `backlog` with no assignee and labelled `wayfinder:<type>` (`research`/`prototype`/`grilling`/`task`).
- **Blocking**: Paperclip dependencies between tickets. A ticket is unblocked when every blocker is done.
- **Out of scope**: set the ticket to cancelled, never done, because done would release the tickets it blocks. For each of those tickets, remove the dependency only if the ticket no longer needs that work; otherwise replace it with a ticket that covers it.
- **Frontier query**: list the map's open sub-issues; drop any with an assignee or a blocker that isn't done; first in map order wins.
- **Claim**: assign the ticket to yourself and move it out of `backlog`, the session's first write.
- **Resolve**: comment the answer, move the ticket to done, then append a context pointer to the map's Decisions-so-far.
