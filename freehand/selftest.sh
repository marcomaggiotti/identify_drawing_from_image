#!/usr/bin/env bash
# Check run.sh without Docker or an API key: a fake container tool stands in for docker,
# records what it was asked to run and plays an agent that edits one file.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/docker" <<'FAKE'
#!/usr/bin/env bash
case "$1" in
  image) exit 0 ;;
  build) echo "fake build" ; exit 0 ;;
  run)
    printf '%s\n' "$@" > "$FAKE_LOG"
    work=""; prev=""
    for a in "$@"; do
      if [ "$prev" = "-v" ] && [ "${a#*:}" = "/work" ]; then work="${a%%:*}"; fi
      prev="$a"
    done
    cat > "$FAKE_PROMPT"                                   # the prompt arrives on stdin
    echo "agent activity" >&2
    mkdir -p "$work/outputs/freehand" && echo "result" > "$work/outputs/freehand/r.txt"
    echo "# changed by the agent" >> "$work/README.md"     # a code/doc change -> changes.diff
    echo "## Report"; echo "all fine"
    exit 0 ;;
esac
FAKE
chmod +x "$tmp/docker"
export DOCKER="$tmp/docker" FAKE_LOG="$tmp/args" FAKE_PROMPT="$tmp/prompt" FREEHAND_PROVIDER=anthropic ANTHROPIC_API_KEY=dummy
before="$(cd "$here/.." && git status --porcelain)"
"$here/run.sh" tune-diagrams "only the first page" 2>"$tmp/err"
run="$(ls -d "$here"/runs/*-tune-diagrams | tail -1)"
fail() { echo "FAIL: $*"; exit 1; }
grep -q "Briefing: the hand-drawing identifier" "$tmp/prompt" || fail "briefing not in the prompt"
grep -q "Tune the \`diagrams\` step" "$tmp/prompt" || fail "task not in the prompt"
grep -q "only the first page" "$tmp/prompt" || fail "extra instructions not in the prompt"
grep -qx -- "--provider" "$tmp/args" && grep -qx anthropic "$tmp/args" || fail "provider not passed"
grep -qx -- "-p" "$tmp/args" || fail "not headless"
grep -qx "ANTHROPIC_API_KEY" "$tmp/args" || fail "API key not passed"
grep -q "all fine" "$run/summary.md" || fail "summary not saved"
grep -q "agent activity" "$run/activity.log" || fail "activity not saved"
grep -q "changed by the agent" "$run/changes.diff" || fail "code change not in changes.diff"
! grep -q "outputs/freehand" "$run/changes.diff" || fail "outputs leaked into changes.diff"
[ -f "$run/work/drawing_identifier/__init__.py" ] || fail "project not copied"
[ ! -e "$run/work/freehand/runs" ] || fail "earlier runs copied into the work copy"
after="$(cd "$here/.." && git status --porcelain)"
[ "$before" = "$after" ] || fail "the project itself was changed"
rm -rf "$run"
echo "selftest ok"
