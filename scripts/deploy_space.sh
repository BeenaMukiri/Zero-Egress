#!/usr/bin/env bash
# Publish the current commit as a Hugging Face Space (public, HTTPS, free).
#
#   HF_TOKEN=hf_xxx bash scripts/deploy_space.sh [space-name]
#
# HF_TOKEN: a Hugging Face access token with "write" permission
#           (huggingface.co -> Settings -> Access Tokens).
# space-name defaults to "zero-egress". The Space is created if it doesn't
# exist, then replaced with a snapshot of HEAD (the Space mirrors GitHub; its
# own history isn't kept). Hugging Face builds the Dockerfile and serves it at
#   https://<user>-<space-name>.hf.space
#
# The token is passed to git through a one-off credential helper, so it is
# never written to disk or into a URL.

set -euo pipefail

SPACE_NAME="${1:-zero-egress}"
: "${HF_TOKEN:?Set HF_TOKEN to a Hugging Face write token}"
export HF_TOKEN

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
if [ -n "$(git status --porcelain)" ]; then
  echo "Uncommitted changes: commit them first (the Space gets HEAD only)." >&2
  exit 1
fi

api() { curl -sS -H "Authorization: Bearer $HF_TOKEN" "$@"; }

HF_USER="$(api https://huggingface.co/api/whoami-v2 | python -c 'import json,sys; print(json.load(sys.stdin)["name"])')"
SPACE="$HF_USER/$SPACE_NAME"
echo "Space: $SPACE"

body="$(mktemp)"
status="$(api -o "$body" -w '%{http_code}' -X POST https://huggingface.co/api/repos/create \
  -H 'Content-Type: application/json' \
  -d "{\"type\":\"space\",\"name\":\"$SPACE_NAME\",\"sdk\":\"docker\",\"private\":false}")"
case "$status" in
  200) echo "Created the Space." ;;
  409) echo "Space already exists; updating it." ;;
  402) echo "Hugging Face refused (HTTP 402): Docker Spaces need a PRO subscription." >&2
       cat "$body" >&2; echo >&2; exit 1 ;;
  *) echo "Couldn't create the Space (HTTP $status):" >&2; cat "$body" >&2; echo >&2; exit 1 ;;
esac

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
git archive HEAD | tar -x -C "$WORK"

# Spaces read their settings from front matter at the top of README.md.
{
  cat <<'YAML'
---
title: Zero-Egress KYC
emoji: 🛂
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
short_description: Offline KYC demo; OCR, face match, liveness
---

YAML
  cat README.md
} > "$WORK/README.md"

COMMIT="$(git rev-parse --short HEAD)"
cd "$WORK"
git init -q -b main
git add -A
git -c user.name="$(git -C "$ROOT" config user.name)" \
    -c user.email="$(git -C "$ROOT" config user.email)" \
    commit -q -m "Deploy $COMMIT from GitHub"
git -c credential.helper= \
    -c credential.helper='!f() { echo username=hf; echo "password=$HF_TOKEN"; }; f' \
    push -q --force "https://huggingface.co/spaces/$SPACE" main

echo
echo "Pushed. Hugging Face is now building it (a few minutes):"
echo "  Space page: https://huggingface.co/spaces/$SPACE"
echo "  Live app:   https://$(echo "$HF_USER-$SPACE_NAME" | tr 'A-Z_.' 'a-z--').hf.space"
