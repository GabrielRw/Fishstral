#!/usr/bin/env bash
set -euo pipefail

HOOKS_DIR="$(git rev-parse --git-path hooks)"
mkdir -p "$HOOKS_DIR"

COMMIT_MSG_HOOK="$HOOKS_DIR/commit-msg"
PRE_PUSH_HOOK="$HOOKS_DIR/pre-push"

cat > "$COMMIT_MSG_HOOK" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

MSG_FILE="$1"
FIRST_LINE="$(head -n 1 "$MSG_FILE")"
PATTERN='^(feat|fix|chore|docs|test|ci|refactor|perf|build|style|merge)(\([a-z0-9/_-]+\))?!?: .+'

if [[ "$FIRST_LINE" =~ $PATTERN ]]; then
  exit 0
fi

echo "Error: commit message does not follow Conventional Commits."
echo "Got: $FIRST_LINE"
echo "Expected pattern: $PATTERN"
echo "Example: feat(forecast): add calibrated oxygen interval baseline"
exit 1
EOF

cat > "$PRE_PUSH_HOOK" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

REMOTE_NAME="${1:-origin}"
ZERO_OID="0000000000000000000000000000000000000000"

while read -r local_ref local_sha remote_ref remote_sha; do
  if [ "$local_sha" = "$ZERO_OID" ]; then
    continue
  fi

  if [ "$remote_ref" = "refs/heads/main" ]; then
    if [ "${ALLOW_MAIN_PUSH:-0}" != "1" ]; then
      echo "Error: direct pushes to main on '$REMOTE_NAME' are blocked."
      echo "Open a pull request instead, or set ALLOW_MAIN_PUSH=1 for initial repo bootstrap."
      exit 1
    fi
  fi

  if [ "$remote_sha" != "$ZERO_OID" ]; then
    if ! git merge-base --is-ancestor "$remote_sha" "$local_sha"; then
      echo "Error: force push (non fast forward update) rejected for $remote_ref on '$REMOTE_NAME'."
      exit 1
    fi
  fi
done

exit 0
EOF

chmod +x "$COMMIT_MSG_HOOK" "$PRE_PUSH_HOOK"
echo "Installed commit-msg and pre-push hooks into $HOOKS_DIR."
