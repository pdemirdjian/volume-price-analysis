# Issue tracker: Paperclip

Issues and specs for this repo live in **Paperclip**, in the **volume-price-analysis** project (one Paperclip project per repo). Use the Paperclip tools (`list_projects`, `create_task`, `search_tasks`, `get_task`, `comment_on_task`, `report_progress`, `set_dependencies`); do not use `gh issue` — GitHub Issues is not the tracker for this repo.

> **History:** this repo used to track work in Linear (team `PDE`). That team is **retired** and read-only history is kept in Linear. Issues were imported into Paperclip and each imported issue carries a link back to its Linear original. Older `PDE-*` references in code comments, commits and docs still point at those Linear issues.

## Conventions

Paperclip issues have a human-readable key (e.g. `PET-12`) and a UUID. `get_task`, `comment_on_task` and `set_dependencies` take the **UUID**, not the key.

- **Create an issue**: call `list_projects` once to get the id of the **volume-price-analysis** project, then `create_task` with that `projectId`, a title, a markdown description (real newlines) and a stable `idempotencyKey`. With no assignee it is assigned to you and can start at once, so pass `status: backlog` if you are only filing it.
- **Find an issue**: `search_tasks` has no project filter. Search by text (`query`), `statuses` and/or `labelFilter`, then keep only results whose `projectId` equals the id of the **volume-price-analysis** project (from `list_projects`); other repos' issues share the same company. Follow `nextCursor` until it is null before treating a list as complete. Each result has an `id` (the UUID) and an `identifier` (the key).
- **Read an issue**: for the task you are working on, use `get_task_context`. For another, take the UUID from `search_tasks`, then `get_task` with that UUID.
- **Comment on an issue**: on the task you are working on, use `report_progress` with a `body` and a stable `idempotencyKey`. On another task you are authorized to comment on, use `comment_on_task` with that task's UUID and a `body`.
- **Apply / remove labels**: there is no label tool. Get label ids with `call_api` `GET /api/companies/{companyId}/labels` (create a missing one with `POST` on the same path, `name` and `color`), then `call_api` `PATCH /api/issues/{id}` with `labelIds`, which replaces the task's whole label set, so include the labels to keep. Use the triage labels `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human` (see `docs/agents/triage-labels.md` where present).
- **Close**: on the task you are working on, finish with `paperclip_finish` (`reportedWorkDisposition: done`); its `summary` is the closing comment. To cancel it (wontfix), or to close another task you are authorized to change, use `call_api` `PATCH /api/issues/{id}` with `status` (`done` or `cancelled`) and a `comment`.

## Pull requests as a triage surface

**PRs as a request surface: no.** _(Set to `yes` if this repo treats external PRs as feature requests; `/triage` reads this flag.)_

PRs live on GitHub. When a PR implements a Paperclip issue, link the issue in the PR title or body.

## When a skill says "publish to the issue tracker"

Create a Paperclip issue in the volume-price-analysis project.

## When a skill says "fetch the relevant ticket"

Find the task with `search_tasks` (keeping only results whose `projectId` is the **volume-price-analysis** project's id), then `get_task` with its UUID. `get_task` returns no comments: for the discussion use `call_api` `GET /api/issues/{id}/comments` (for the task you are working on, `get_task_context` and `get_task_history`).

## Wayfinding operations

Used by `/wayfinder`. The **map** is a single Paperclip issue with **child** issues as tickets.

- **Map**: a single issue labelled `wayfinder:map`, holding the Notes / Decisions-so-far / Fog body. Keep it top-level, because agents nest only one level (a child of a sub-issue is placed beside it): create it with `status: backlog` and, if `create_task` gave it a parent, clear that with `call_api` `PATCH /api/issues/{id}` `{"parentId": null}` before adding tickets.
- **Child ticket**: a sub-issue of the map: pass the map's UUID as `parentTaskId`, with `status: backlog`, to `create_task`. It assigns the ticket to you when no assignee is given, so then unassign it with `call_api` `PATCH /api/issues/{id}` `{"assigneeAgentId": null}`. Labels: `wayfinder:<type>` (`research`/`prototype`/`grilling`/`task`). Once claimed, assign the ticket to the driving dev.
- **Blocking**: Paperclip issue dependencies. For a new ticket, pass `blockedByTaskIds` to `create_task`. For the task you are working on, `set_dependencies` replaces its whole blocker set, so include any blockers you want to keep. A ticket is unblocked when every blocker is done.
- **Frontier query**: list the map's open sub-issues; drop any with an open blocker or an assignee; first in map order wins.
- **Claim**: assign the issue to yourself with `reassign_task` (your agent id from `get_identity`; current assignee and `statusVersion` from `search_tasks`), the session's first write.
- **Resolve**: comment the answer, move the issue to done, then append a context pointer to the map's Decisions-so-far.
