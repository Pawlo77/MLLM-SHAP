#!/usr/bin/env bash
# After an agent edits Python (PostToolUse): once per session, ask for a reviewer pass
# before hand-off. Marker: $TMPDIR/agent-kit-review.<session key>.
source "$(dirname "$0")/lib.sh"
source "$(dirname "$0")/gate_lib.sh"
command -v jq >/dev/null 2>&1 || exit 0
grep -q '\.py$' <<<"$(edited_file)" || exit 0
marker="${TMPDIR:-/tmp}/agent-kit-review.$(session_key)"
[ -e "$marker" ] && exit 0
: >"$marker"
emit_context PostToolUse "Python changed: before hand-off run agent reviewer on the changed files and apply its findings." "review due"
