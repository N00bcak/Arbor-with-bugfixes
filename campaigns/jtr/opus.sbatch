#!/usr/bin/env bash
#SBATCH --job-name=arbor-jtr
#SBATCH --partition=long
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=16:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/arbor-baseline_%j.out
#SBATCH --error=logs/arbor-baseline_%j.err

set -euo pipefail

umask 077
export JTR_MODEL_PROFILE=opus JTR_PROTOCOL=dev20-repeat JTR_ISOLATION=landlock JTR_PUBLIC_ONLY=1 JTR_RESPONSE_READ_SECONDS=900
: "${ARBOR_SOURCE:?Set to pinned checkout}"
test "$(git -C "$ARBOR_SOURCE" rev-parse HEAD)" = "$(cat "$ARBOR_SOURCE/../revision")"
# Match the fixed 16-hour allocation when Slurm omits the end timestamp.
export JTR_JOB_END="${SLURM_JOB_END_TIME:-$((${SLURM_JOB_START_TIME:-$(date +%s)} + 57600))}"
ROOT="${SLURM_SUBMIT_DIR:?Submit from a fresh task directory}"
SOURCE="${ARBOR_SOURCE:?Set to the deployed local Arbor checkout}"
CAMPAIGN="$SOURCE/campaigns/jtr"
test "$(git -C "$ROOT/task_repo" rev-parse HEAD)" = 03dc2f05b0f511d02e4a426e33af56e269a96f1d
test -z "$(git -C "$ROOT/task_repo" status --porcelain)"
test ! -e "$ROOT/task_repo/.arbor"
test -z "$(git -C "$SOURCE" status --porcelain)"
git -C "$SOURCE" rev-parse HEAD
case "${JTR_ISOLATION:-bubblewrap}" in
  landlock)
    export JTR_ISOLATION=landlock
    export JTR_PIN_JUDGE="${JTR_PIN_JUDGE-1}"
    case "$JTR_PIN_JUDGE" in
      0|1) echo "JTR_PIN_JUDGE=$JTR_PIN_JUDGE" ;;
      *) echo 'Expected JTR_PIN_JUDGE=0 or 1' >&2; exit 1 ;;
    esac
    ;;
  bubblewrap) command -v bwrap ;;
  *) echo 'Unrecognized isolation backend' >&2; exit 1 ;;
esac
# Use the pinned checkout with the existing venv's dependencies. Do not alter
# the user's editable installation or allow its older checkout into Landlock.
if [[ "${JTR_PROTOCOL:-heldout}" == dev20-repeat ]]; then
  echo 'DEV ONLY. All comparisons use the same 20 training queries.'
  sha256sum --check --quiet workloads.sha256
  test ! -e judge_holdout
  test ! -e judge_staging/judge/workloads/final
elif [[ "${JTR_PROTOCOL:-heldout}" != heldout ]]; then
  exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/runtime-home/pkg"
mkdir -p "$PYTHONPATH"
ln -sT "$SOURCE/src" "$PYTHONPATH/arbor"
python3 "$CAMPAIGN/check_isolation.py"
ARBOR_BIN="$HOME/.venvs/arbor/bin/arbor"
ARBOR_PY="$HOME/.venvs/arbor/bin/python"
test "$(cd "$SOURCE" && pwd -P)/src" = "$("$ARBOR_PY" -c 'import arbor,pathlib; print(pathlib.Path(arbor.__file__).resolve().parent)')"
"$ARBOR_PY" -c 'from arbor.coordinator.jtr import Campaign'


export TMPDIR="$ROOT/tmp/job_${SLURM_JOB_ID}"
export TIKTOKEN_CACHE_DIR="$HOME/.cache/tiktoken"
export GIT_CONFIG_GLOBAL=/dev/null
export GIT_CONFIG_NOSYSTEM=1
mkdir -p "$TMPDIR" "$ROOT/runtime-home/.arbor"

echo "=== JOB INFO ==="
case "${JTR_COMPACT_SKILLS:-0}" in
  0|1) export JTR_COMPACT_SKILLS="${JTR_COMPACT_SKILLS:-0}" ;;
  *) echo 'Expected JTR_COMPACT_SKILLS=0 or 1' >&2; exit 1 ;;
esac
echo "JTR_COMPACT_SKILLS=$JTR_COMPACT_SKILLS"
echo "JTR_RESPONSE_READ_SECONDS=${JTR_RESPONSE_READ_SECONDS-use-config}"
echo "job_id=${SLURM_JOB_ID} host=$(hostname) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
git -C "$ROOT/task_repo" rev-parse HEAD

unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN CLAUDE_CODE_OAUTH_TOKEN OPENAI_API_KEY
: "${CLAUDE_CONFIG_DIR:?Set to private Claude config directory}"
export CLI="$(readlink -f "$HOME/.local/bin/claude")"
export PATH="$HOME/.local/bin:$PATH"
test -x "$CLI"
test "$(stat -c %a "$CLAUDE_CONFIG_DIR")" = 700
export JTR_TIME_ONLY="${JTR_TIME_ONLY:-0}"
case "$JTR_TIME_ONLY" in
  0) export JTR_MODEL=claude-opus-5-5 JTR_EFFORT=high ;;
  1) export JTR_MODEL=claude-opus-5-6 JTR_EFFORT=medium ;;
  *) exit 1 ;;
esac
export DISABLE_AUTOUPDATER=1
EFFECTIVE="$ROOT/logs/config_${SLURM_JOB_ID}.yaml"
"$ARBOR_PY" - "$CAMPAIGN/config.yaml" "$EFFECTIVE" <<'PROFILE'
import os, sys, yaml
from arbor.core.config_resolve import resolve_config
with open(sys.argv[1]) as source:
    settings = yaml.safe_load(source)
model, effort = os.environ["JTR_MODEL"], os.environ["JTR_EFFORT"]
settings["llm"].update(model=model, reasoning_effort=effort, reasoning_summary="none")
settings["llm"].pop("base_url",None)
settings["llm"]["provider"]="claude-native"
mode = os.getenv("JTR_FIXED_CYCLES", "0")
if mode not in ("0", "1"):
    raise ValueError("Expected JTR_FIXED_CYCLES=0 or 1")
fixed = mode == "1"
timed = os.environ["JTR_TIME_ONLY"] == "1"
if timed:
    if fixed:
        raise ValueError("Conflicting stop modes")
    settings.update(jtr_time_only=True, max_cycles=0)
settings.update(jtr_fixed_cycles=fixed, jtr_role_prompts=True, jtr_executor_budget_hints=False, jtr_text_completion=True)
with open(sys.argv[2], "x") as output:
    yaml.safe_dump(settings, output, sort_keys=False)
config = resolve_config(yaml_path=sys.argv[2], role="coordinator")
if (config.effective_meta_model, config.llm.model, config.llm.reasoning_effort) != (model, model, effort):
    raise RuntimeError("JTR profile mismatch")
from arbor.coordinator.prompts import build_coordinator_system_prompt
prompt = build_coordinator_system_prompt(config)
if not (config.jtr_guardrails and config.jtr_role_prompts and config.jtr_text_completion
        and config.jtr_exclude_failed_waits and not config.jtr_executor_budget_hints
        and "FinishResearch" not in prompt and "After at least one experiment" not in prompt
        and config.jtr_fixed_cycles == fixed and config.max_cycles == (0 if timed else 20)
        and config.jtr_time_only == timed and config.time_budget == 50400
        and (not timed or ('Every response must call a tool' in prompt and 'stop when done' not in prompt and 'When to Stop' not in prompt))
        and ("Diminishing returns across recent experiments" in prompt) == (not fixed and not timed)
        and ("Continue until Arbor counts 20 cycles" in prompt) == fixed
        and config.executor_timeout == 172800 and config.max_retries == 3 and config.convergence.stop_after is None and effort == ("medium" if timed else "high")):
    raise RuntimeError("Unexpected Opus trial settings")
print("Checked guarded profile", model, effort, "time_only", timed, flush=True)
PROFILE
python3 "$CAMPAIGN/landlock_exec.py" \
  --ro /usr --ro /lib --ro /lib64 --ro /bin --ro /sbin --ro /etc --ro /proc --ro /sys \
  --rw /dev/null --rw /dev/zero --rw /dev/urandom --rw /dev/random --rw /dev/pts \
  --ro /run/systemd/resolve \
  --ro "$CLI" --rw "$CLAUDE_CONFIG_DIR" \
  --ro "$HOME/.cache/tiktoken" \
  --ro "$HOME/.venvs/arbor" \
  --ro "$SOURCE" --ro "$PYTHONPATH" \
  --ro "$EFFECTIVE" \
  --rw "$ROOT/task_repo" \
  --rw "$TMPDIR" \
  --rw "$ROOT/runtime-home/.arbor" \
  -- /usr/bin/env HOME="$ROOT/runtime-home" "$ARBOR_PY" - <<'CHECK'
import os, subprocess, json
from arbor.core.llm.claude_native import ClaudeSession,cli_env
r=subprocess.run(["claude","auth","status","--json"],env=cli_env(),capture_output=True,timeout=25)
status=json.loads(r.stdout)
if not status.get("loggedIn") or status.get("authMethod")!="claude.ai":
    raise SystemExit("Claude subscription login required")
print("Claude subscription login present",flush=True)
session=ClaudeSession(model=os.environ["JTR_MODEL"], effort=os.environ["JTR_EFFORT"], system="Use the Ready tool once. After its result respond READY.", tools=[dict(name="Ready",description="Check readiness",input_schema={"type":"object","properties":{}})],timeout=90)
try:
    first=session.send("Check readiness with Ready now.")
    if len(first.calls)!=1 or first.calls[0].name!="Ready": raise RuntimeError("Missing Ready tool")
    session.publish(first.calls[0].index,"READY",False)
    final=session.wait()
    if final.text.strip()!="READY" or final.calls: raise RuntimeError("Readiness answer failed")
    if not any(e.get("type")=="assistant" and e["message"].get("model")==os.environ["JTR_MODEL"] for e in map(json.loads,(l for l in session.lines if l.startswith("{")))): raise RuntimeError("Wrong Claude model")
    print("Native preflight OK", os.environ["JTR_MODEL"], os.environ["JTR_EFFORT"],flush=True)
finally:
    session.dispose()
CHECK
# 2. Start local eval_server (outside Landlock; sole reader of judge_staging/)
export JTR_ROOT="$ROOT"
export ARBOR_JTR_SOCKET="$(mktemp -d /tmp/arbor-jtr.XXXXXXXX)/judge.sock"
python3 "$CAMPAIGN/eval_server.py" > "$ROOT/logs/eval_server_${SLURM_JOB_ID}.log" 2>&1 &
EVAL_PID=$!

cleanup() {
  rm -f -- "$ARBOR_JTR_SOCKET"
  rmdir "${ARBOR_JTR_SOCKET%/*}"
  echo "=== CLEANUP $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  kill "$EVAL_PID" 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 30); do
  if test -S "$ARBOR_JTR_SOCKET"; then break; fi
  sleep 0.5
done
kill -0 "$EVAL_PID"
test -S "$ARBOR_JTR_SOCKET"
ARBOR_PID=""
handle_usr1() {
  echo "=== RECEIVED USR1 AT $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  if [ -n "$ARBOR_PID" ]; then
    kill -TERM "$ARBOR_PID" 2>/dev/null || true
  fi
}
trap handle_usr1 USR1

TASK_PROMPT="Read README.md first. Maximize the join-tree dev score. Propose ideas with TreeAddNode and delegate implementation to executors. Only 2phase_nsa/binary_plan/rewrite_policy.py may change (64 KiB limit). Use Evaluate for dev inside executors. Only GitMergeBranch may promote verified candidates."

# 3. Launch Arbor INSIDE Landlock ABI 4 confinement (cannot read judge_staging/, ~/.config/, or $HOME)
python3 "$CAMPAIGN/landlock_exec.py" \
  --ro /usr --ro /lib --ro /lib64 --ro /bin --ro /sbin --ro /etc --ro /proc --ro /sys \
  --rw /dev/null --rw /dev/zero --rw /dev/urandom --rw /dev/random --rw /dev/pts \
  --ro /run/systemd/resolve \
  --ro "$CLI" --rw "$CLAUDE_CONFIG_DIR" \
  --ro "$HOME/.cache/tiktoken" \
  --ro "$HOME/.venvs/arbor" \
  --ro "$SOURCE" --ro "$PYTHONPATH" \
  --ro "$EFFECTIVE" \
  --rw "$ROOT/task_repo" \
  --rw "$TMPDIR" \
  --rw "$ROOT/runtime-home/.arbor" \
  -- /usr/bin/env HOME="$ROOT/runtime-home" "$ARBOR_BIN" run \
    --config "$EFFECTIVE" \
    --yes --yes-cwd "$ROOT/task_repo" \
    --no-dashboard-input --no-webui --no-followup \
    "$TASK_PROMPT" &
ARBOR_PID=$!
RC=0
wait "$ARBOR_PID" || RC=$?
echo "=== ARBOR EXIT rc=${RC} end=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
if [ "$RC" -eq 0 ]; then
  "$ARBOR_PY" "$CAMPAIGN/audit.py" "$ROOT" "$SLURM_JOB_ID"
fi
exit "$RC"
