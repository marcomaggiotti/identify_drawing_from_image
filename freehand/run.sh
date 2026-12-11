#!/usr/bin/env bash
# Run a FreeHand agent on a throw-away copy of this project, inside a container.
#
#   freehand/run.sh build                      build the container image (once, and after dependency changes)
#   freehand/run.sh login [openai|anthropic]   sign FreeHand in (stored in freehand/.home, never in the project)
#   freehand/run.sh TASK [more instructions]   TASK = a file name in freehand/tasks/ (without .md) or free text
#
# Settings (environment variables):
#   FREEHAND_PROVIDER   e.g. anthropic (default: FreeHand's own default, OpenAI)
#   FREEHAND_MODEL      a model name for that provider
#   FREEHAND_ARGS       any other FreeHand flags, e.g. "--effort high"
#   OPENAI_API_KEY / ANTHROPIC_API_KEY   passed to the container when set
#   DOCKER              the container tool (default: docker; podman works too)
#   FREEHAND_IMAGE      image name (default: drawid-freehand)
#
# Each run gets freehand/runs/<time>-<task>/ with:
#   work/          the project copy the agent worked in (its outputs in work/outputs/freehand/)
#   prompt.md      exactly what the agent was asked
#   summary.md     its final report
#   activity.log   what it did, command by command
#   changes.diff   the code it changed, if any (your own copy is never touched)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/.." && pwd)"
docker="${DOCKER:-docker}"
image="${FREEHAND_IMAGE:-drawid-freehand}"
home_dir="$here/.home"

die() { echo "freehand/run.sh: $*" >&2; exit 2; }

build() {
  echo "Building $image (FreeHand + the project's dependencies) ..." >&2
  "$docker" build -f "$here/Dockerfile" -t "$image" "$root"
}

ensure_image() {
  "$docker" image inspect "$image" >/dev/null 2>&1 || build
}

# the container runs as you, so files it writes stay yours
user_args=(--user "$(id -u):$(id -g)" -e HOME=/tmp)
key_args=()
for k in OPENAI_API_KEY ANTHROPIC_API_KEY; do
  if [ -n "${!k:-}" ]; then key_args+=(-e "$k"); fi
done
fh_args=()
[ -n "${FREEHAND_PROVIDER:-}" ] && fh_args+=(--provider "$FREEHAND_PROVIDER")
[ -n "${FREEHAND_MODEL:-}" ] && fh_args+=(--model "$FREEHAND_MODEL")
# shellcheck disable=SC2206
[ -n "${FREEHAND_ARGS:-}" ] && fh_args+=(${FREEHAND_ARGS})

case "${1:-}" in
  "" | -h | --help)
    sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    echo; echo "Tasks:"; for t in "$here"/tasks/*.md; do echo "  $(basename "$t" .md)"; done
    exit 0 ;;
esac
command -v "$docker" >/dev/null 2>&1 || die "'$docker' not found: install Docker (or set DOCKER=podman)."
case "$1" in
  build)
    build; exit 0 ;;
  login)
    ensure_image; mkdir -p "$home_dir"
    exec "$docker" run --rm -it "${user_args[@]}" -v "$home_dir":/freehand-home "$image" login ${2:+"$2"} ;;
esac

task="$1"; shift
extra="$*"
if [ -f "$here/tasks/$task.md" ]; then
  task_text="$(cat "$here/tasks/$task.md")"; label="$task"
else
  task_text="$task"; label="custom"
fi

ensure_image
mkdir -p "$home_dir"
run="$here/runs/$(date +%Y%m%d-%H%M%S)-$label"
work="$run/work"
mkdir -p "$work"

# 1. a copy of the project as it is now (tracked and new files, not ignored ones, not the runs)
(cd "$root" && git ls-files -z -co --exclude-standard \
   | grep -zv -e '^freehand/runs/' -e '^freehand/\.home/' \
   | tar --null -T - -cf -) | tar -xf - -C "$work"
# a private git history in the copy, so the agent's code changes can be shown as a diff
git -C "$work" init -q
git -C "$work" add -A
git -C "$work" -c user.name=drawid -c user.email=drawid@localhost commit -qm "project as given to the agent"

# 2. the prompt: the briefing, then the task
{
  cat "$here/guide.md"
  printf '\n# Your task\n\n%s\n' "$task_text"
  if [ -n "$extra" ]; then printf '\n%s\n' "$extra"; fi
} > "$run/prompt.md"

# 3. the agent, headless, in the container: only the copy is mounted
echo "Running FreeHand on a copy of the project: $run" >&2
set +e
"$docker" run --rm -i "${user_args[@]}" "${key_args[@]}" \
  -v "$work":/work -v "$home_dir":/freehand-home \
  "$image" "${fh_args[@]}" -p - < "$run/prompt.md" \
  > "$run/summary.md" 2> >(tee "$run/activity.log" >&2)
status=$?
set -e

# 4. what changed in the code (outputs excluded)
git -C "$work" add -A
git -C "$work" diff --cached HEAD -- . ':(exclude)outputs' > "$run/changes.diff" || true
[ -s "$run/changes.diff" ] || rm -f "$run/changes.diff"

echo >&2
echo "Summary:      $run/summary.md" >&2
[ -d "$work/outputs/freehand" ] && echo "Its outputs:  $work/outputs/freehand/" >&2
[ -f "$run/changes.diff" ] && echo "Code changes: $run/changes.diff  (apply with: git apply $run/changes.diff)" >&2
exit $status
