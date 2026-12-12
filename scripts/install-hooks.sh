#!/usr/bin/env bash
# Install the AutoMaX git pre-commit hook (ported from finter).
# The hook runs ruff and mypy (.pre-commit-config.yaml), then the unit and
# property tests, and rejects the commit if any of them fails.
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
HOOK_DIR="$REPO_ROOT/.git/hooks"
HOOK_PATH="$HOOK_DIR/pre-commit"

mkdir -p "$HOOK_DIR"

cat > "$HOOK_PATH" <<'HOOK'
#!/usr/bin/env bash
# AutoMaX pre-commit hook — lint, types, tests; reject commit on failure.
set -euo pipefail
echo "[pre-commit] running: ruff + mypy (.pre-commit-config.yaml)"
if ! uv run --extra dev pre-commit run; then
    echo "[pre-commit] lint or types failed — commit rejected." >&2
    exit 1
fi
echo "[pre-commit] running: uv run --extra dev pytest tests/unit tests/property -q"
if ! uv run --extra dev pytest tests/unit tests/property -q; then
    echo "[pre-commit] tests failed — commit rejected." >&2
    exit 1
fi
echo "[pre-commit] tests passed."
HOOK

chmod +x "$HOOK_PATH"
echo "Installed pre-commit hook at $HOOK_PATH"
