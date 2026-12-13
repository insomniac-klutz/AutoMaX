# AutoMaX (amx): project rules

These win over CLAUDE.md.

- Read HANDOFF.md §1-8 before any change. §6-7 are normative, as amended by C1-C17 in TODO.md.
- Build in milestone order (HANDOFF §14), A0-A4. Start no milestone before its gate passes.
- Unanswered OQ.md entries take their **Assumed:** line when their milestone starts. Log every decision in HANDOFF §17.2 too. G1-G3, Q1-Q28 are the owner's, untagged.
- NEVER read, list, grep or write $AMX_VAULT, any `vault/`, `folds/calib` or `folds/sealed` path. Never print label columns of non-dev folds.
- In search sessions do not edit src/amx/{cert,eval,split,warden,loss}/**, tests/{statistical,redteam}/**, claude-plugin/hooks/**, .claude/settings*. Changes there need a decision-log entry and owner approval.
- One change per experiment. Record hypothesis and outcome with `amx ledger add`.
- LLM output never decides acceptance. Acceptance = `amx eval` JSON + the rule in program.md.
- Every statistical formula needs a Monte Carlo test. Label guarantee types truthfully.
- No domain strings (dataset, column, industry names) in src/, claude-plugin/, programs/ (D17).
- Style: ruff; mypy strict on spec/cert/loss; pydantic v2; logging, not print.
- Tests: `src/amx/<pkg>/foo.py` → `tests/unit/<pkg>/test_foo.py`.
- Commands: `make check` (gate), `make contract`, `make stat`, `make e2e-small`, `make redteam`; one file: `uv run --extra dev pytest <path>`.
- Hook install: `uv sync --extra dev && bash scripts/install-hooks.sh`.
- Verify Claude Code hooks, skills, subagents and flags against https://code.claude.com/docs before use. Run `claude plugin validate`.
