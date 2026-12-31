#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 [--public | --private]"
  echo ""
  echo "Creates GabrielRw/Fishstral on GitHub, pushes main and tag v0.1.0,"
  echo "and applies .github/ruleset-main.json for main branch protection."
  exit 1
}

if [ "$#" -ne 1 ]; then
  usage
fi

case "$1" in
  --public)
    VISIBILITY_FLAG="--public"
    ;;
  --private)
    VISIBILITY_FLAG="--private"
    ;;
  *)
    echo "Error: expected --public or --private, got '$1'"
    usage
    ;;
esac

REPO_SLUG="GabrielRw/Fishstral"
RULESET_FILE=".github/ruleset-main.json"
BOOTSTRAP_TAG="v0.1.0"

if ! command -v gh >/dev/null 2>&1; then
  echo "Error: GitHub CLI (gh) is required but not installed."
  exit 1
fi

if [ ! -f "$RULESET_FILE" ]; then
  echo "Error: missing ruleset file $RULESET_FILE."
  exit 1
fi

if ! gh auth status >/dev/null 2>&1; then
  echo "Error: gh is not authenticated. Run 'gh auth login' first."
  exit 1
fi

if git remote get-url origin >/dev/null 2>&1; then
  echo "Error: git remote 'origin' already exists. Aborting to avoid overwriting it."
  exit 1
fi

echo "Creating GitHub repository $REPO_SLUG ($VISIBILITY_FLAG)..."
gh repo create "$REPO_SLUG" "$VISIBILITY_FLAG" --source=. --remote=origin

echo "Pushing main branch for initial bootstrap..."
ALLOW_MAIN_PUSH=1 git push -u origin main

if git rev-parse "$BOOTSTRAP_TAG" >/dev/null 2>&1; then
  echo "Pushing tag $BOOTSTRAP_TAG..."
  ALLOW_MAIN_PUSH=1 git push origin "$BOOTSTRAP_TAG"
else
  echo "Tag $BOOTSTRAP_TAG does not exist locally yet, skipping tag push."
fi

echo "Applying main branch protection ruleset from $RULESET_FILE..."
gh api "repos/$REPO_SLUG/rulesets" --method POST --input "$RULESET_FILE"

echo "Done. Repository $REPO_SLUG is created and protected."
