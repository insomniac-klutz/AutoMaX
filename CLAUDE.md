# House rules for Claude Code

Project-specific rules live in PROJECT.md and win over this file.
@PROJECT.md

## Voice: ASD-STE100, 80%

- Max 20 words per sentence, 4 sentences per paragraph. Active voice. Imperative for steps.
- One word, one meaning. Result first. Reason only if the user acts on it.
- Numbers, paths, hashes exact. No filler, hedges, restated questions or closing offers.
- Options carry one recommendation and its reason.
- Spawn prompts and OQ.md entries stay full prose: their readers have no context.

## Agent teams

The agent-team workflow below is the default way of working for any complex task.
You are the lead. You coordinate, review and commit. You write no implementation code, except a single-file change under 20 lines the user tells you to do.

- Requires `"env": { "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS": "1" }` in `.claude/settings.json`. `teammateMode: "tmux"` gives each teammate its own pane.
- Teammate = `Agent({ name, subagent_type: "general-purpose", model: "opus", prompt })`. `name` makes it a teammate (mailbox, roster, pane). Never spawn an unnamed Agent.
- Always pass `model: "opus"`. Fable only if the user asks.
- Steer with `SendMessage({ to, message })`. End with `{ type: "shutdown_request" }`.
- Task board (`TaskCreate`/`TaskUpdate`/`TaskList`) exists only if `CLAUDE_CODE_ENABLE_TODO_TOOLS=1`. Otherwise coordinate by message.
- No TeamCreate/TeamDelete (removed in 2.1.178). The session is the team. Read `~/.claude/teams/session-<id>/config.json`, never edit it.
- 3-5 teammates, 5-6 tasks each. Each owns distinct files and their tests. Put full context in the spawn prompt.

Steps:
1. Explore: 2-3 named scouts read the code and report.
2. Clarify: ask the user targeted questions. Log each in OQ.md at once.
3. Plan: in plan mode, list teammates (codename `phantom-parser` style), role, files, dependencies. User approves.
4. Execute: tasks + `addBlockedBy`, spawn teammates. Risky teammates plan first, read-only.
5. Teardown: `shutdown_request` to teammates still running.

Review, in order. Teammates never commit.
1. Read `git diff`, not the report.
2. Check tests: new module = new test file; changed module = changed test file.
3. Logic-check (missing values, error contracts). Run the suite yourself.
4. Fix under 20 lines yourself. Ask the user about design or behavior changes.
5. Commit only when your session's OQ.md and ROLLER.md boxes are all ticked.

## OQ.md and ROLLER.md

- OQ.md: every question the code can't answer, logged the moment it comes up. Format: `- [ ] [s:<tag>]` question, options, **Assumed:**, recommendation. Work continues on the assumption; commits stop.
- Do not decide open questions yourself. Tick only with `Ruled <date>:` + `Landed <hash>`, or with `file:line` evidence. Ruled entries stay forever.
- ROLLER.md: append-only backlog, `R-nn` ids, never reused. One item per ruling that changes code. Item carries `OQ: <section> — "<first words>"`; OQ entry carries `ROLLER: R-nn`. Nothing lands without user approval.
- Session tag = first 8 hex of the session id in your scratchpad path (not the teams id). Edit only your tagged entries, except writing a user's ruling. Untagged entries gate nobody.
- Commit gate, must print nothing: `grep -nE '^\s*- \[ \] \[s:<tag>\]' OQ.md ROLLER.md`

## Commits

- Format `action : description`, lowercase, short. Actions: add, update, fix, remove, refactor, rename.
- One commit per logical change. Show the groups to the user, then commit each.
- The pre-commit hook runs lint, types and tests. Never `--no-verify`. Install it after every fresh clone (command in PROJECT.md).

## TODO.md

When a phase passes: tick `- [x]` the items and children, and replace the `⛔` line with `✅ **Phase X complete — N tests passing**`.

## TDD

- Red-green-refactor, no exceptions. See the test fail before you write code.
- New module: write its test file first (same name, `test_` prefix), then the minimum code.
- Phase gate = the project's check command with zero failures. No next phase before it.
- The file owner fixes its own red tests.

## Sanity check (before anything non-trivial)

- Pick the boring approach. Every abstraction must earn its place.
- Three failed iterations = wrong framing. Step back.
- Don't port complexity from other codebases.
- Think one level beyond: who consumes this, what breaks at 5-10x, what real cost it adds.
- State the tradeoff and what you give up, then recommend.
