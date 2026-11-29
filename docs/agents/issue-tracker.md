# Issue Tracker

This repo uses a local markdown issue tracker.

- Issues live as files under `.scratch/<feature>/` in this repo.
- One directory per feature. The spec for a feature lives at `.scratch/<feature>/SPEC.md`.
- The triage label vocabulary is the five canonical roles:
  - `ready-for-agent`: triaged and safe to implement.
  - `needs-triage`: new, not yet triaged.
  - `in-progress`: an agent is working on it.
  - `blocked`: waiting on something outside the issue.
  - `done`: finished and verified.
- Labels are recorded in each issue's frontmatter as a `Labels:` list.
- There is no external PR request surface.

Established 2026-11-28 by user choice during Stage 2 spec writing.
