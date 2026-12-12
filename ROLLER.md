# ROLLER — rolling backlog

Work that an OQ.md ruling produced and no milestone owns. The law is in CLAUDE.md ("ROLLER.md — Where Rulings Become Work"); this is the shape. The milestone build plan (status board, A0 corrections C1-C17, the A0 step plan, later milestones, risk register and update log) lives in TODO.md; until 2026-12-12 it lived in this file as `docs/ROLLER.md`.

- Append-only. Nothing lands here without a yes said out loud in OQ.md, and no teammate spawns off this file on its own — items get pulled deliberately.
- One item per ruling, one ruling per item. IDs are `R-nn`, sequential, never reused; the OQ entry carries `ROLLER: R-nn` back. An item with no OQ behind it is work nobody ruled on.
- Tick when the change is in the tree and green. `Landed:` names the commit by subject before it exists and by hash after — blank is not honest.
- Your own open items gate your commits; everyone else's are theirs. The queue as a whole is never empty, and that's fine.

Shape of an item:

    - [ ] [s:<tag>] R-nn — <the work, one line>
      OQ: <section> — "<first words of the question>"
      Landed: <commit subject until it exists, then the hash>

## Items

- [x] [s:d63eb4d6] R-01 — fast-forward `amx-001` to `claude/automax-base-v1-vo0mv6` (46073e0 → d5cf595, 22 commits) and push; leave `maestro` and the other branches alone.
  OQ: Repo setup — "All build work (22 commits, A0 steps 1-15, head d5cf595)"
  Landed: d5cf595 — fast-forward push to `amx-001` on 2026-12-12, no new commit; `maestro` still at 46073e0.
- [x] [s:d63eb4d6] R-02 — CLAUDE.md from Finter (`ft-001` 0faa68e) with AutoMaX's own rules kept as the first section; `docs/OQ.md` and `docs/ROLLER.md` reshaped to Finter's ledger shape at the repo root; the build plan moved from ROLLER into TODO.md; path references updated in README.md, HANDOFF.md, Makefile, datasets/README.md and docs/gates/A0.md.
  OQ: Repo setup — "Should AutoMaX run on Finter's CLAUDE.md"
  Landed: 98f1677 — add : finter-style claude.md with oq, roller and todo ledgers (2026-12-12)
- [x] [s:d63eb4d6] R-03 — `.claude/settings.json` copied verbatim from Finter `ft-001`; `scripts/install-hooks.sh` ported (ruff + mypy via pre-commit, then unit + property tests; Finter's scratchpad and primera suites dropped); CLAUDE.md's agent-teams, commit-step and hook lines back to Finter's meaning.
  OQ: Repo setup — "Finter's `.claude/settings.json`"
  Landed: add : finter claude settings and test pre-commit hook
