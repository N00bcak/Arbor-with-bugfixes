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

# SoCLaaS Responses API transport, outside the task sandbox.
case "${JTR_MODEL_PROFILE:-legacy}" in
  legacy) export JTR_MODEL=x-test-2 JTR_EFFORT=medium ;;
  flash) export JTR_MODEL=deepseek-v4.1-flash JTR_EFFORT=high ;;
  *) echo 'Unknown JTR_MODEL_PROFILE' >&2; exit 1 ;;
esac
# The public "arbor run" entrypoint takes --config, unlike the internal
# coordinator parser which also has individual model flags.
EFFECTIVE="$ROOT/logs/config_${SLURM_JOB_ID}.yaml"
"$ARBOR_PY" - "$CAMPAIGN/config.yaml" "$EFFECTIVE" <<'PROFILE'
import os, sys, yaml
from arbor.core.config_resolve import resolve_config
with open(sys.argv[1]) as source:
    settings = yaml.safe_load(source)
model, effort = os.environ["JTR_MODEL"], os.environ["JTR_EFFORT"]
settings["llm"].update(model=model, reasoning_effort=effort)
with open(sys.argv[2], "x") as output:
    yaml.safe_dump(settings, output, sort_keys=False)
config = resolve_config(yaml_path=sys.argv[2], role="coordinator")
if (config.effective_meta_model, config.llm.model, config.llm.reasoning_effort) != (model, model, effort):
    raise RuntimeError("JTR profile mismatch")
PROFILE
export OPENAI_API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
export DMT_UPSTREAM_BASE_URL="https://soclaas-api.comp.nus.edu.sg/v1"
export DMT_PROXY_PORT=18080 DMT_PROXY_MAX_CONCURRENT=6
export DMT_PROXY_LOG="$ROOT/logs/proxy_${SLURM_JOB_ID}.jsonl"
export ARBOR_PROVIDER_RECEIPTS="$ROOT/logs/receipts_${SLURM_JOB_ID}"
mkdir -m 700 "$ARBOR_PROVIDER_RECEIPTS"
(
  source "$HOME/.config/arbor-jtr/soclaastkai.env"
  export SOCLAAS_TKAI_API_KEY
  exec "$ARBOR_PY" "$CAMPAIGN/proxy.py"
) > "$ROOT/logs/proxy_${SLURM_JOB_ID}.stdout" 2>&1 &
PROXY_PID=$!

# 2. Start local eval_server (outside Landlock; sole reader of judge_staging/)
export JTR_ROOT="$ROOT"
export ARBOR_JTR_SOCKET="$(mktemp -d /tmp/arbor-jtr.XXXXXXXX)/judge.sock"
python3 "$CAMPAIGN/eval_server.py" > "$ROOT/logs/eval_server_${SLURM_JOB_ID}.log" 2>&1 &
EVAL_PID=$!

cleanup() {
  rm -f -- "$ARBOR_JTR_SOCKET"
  rmdir "${ARBOR_JTR_SOCKET%/*}"
  echo "=== CLEANUP $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  kill "$PROXY_PID" "$EVAL_PID" 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:18080/__proxy/health >/dev/null 2>&1 \
     && test -S "$ARBOR_JTR_SOCKET"; then break; fi
  sleep 0.5
done
kill -0 "$PROXY_PID" "$EVAL_PID"
test -S "$ARBOR_JTR_SOCKET"
env -u JTR_RESPONSE_READ_SECONDS "$ARBOR_PY" - <<'CHECK'
import asyncio, os
from arbor.core.llm.openai_responses import OpenAIResponsesProvider
async def main():
    model, effort = os.environ["JTR_MODEL"], os.environ["JTR_EFFORT"]
    provider = OpenAIResponsesProvider(model=model, api_key=os.environ["OPENAI_API_KEY"],
        base_url="http://127.0.0.1:18080/v1", reasoning_effort=effort, timeout=180)
    reply = await provider.create(system="Reply with READY.", messages=[{"role":"user","content":"Reply with READY."}], max_tokens=65536)
    if reply.model != model or reply.get_text().strip() != "READY":
        raise RuntimeError(f"SoCLaaS preflight failed: model={reply.model!r}, ready={reply.get_text().strip() == 'READY'}")
    print(f"SOCLAAS PREFLIGHT OK model={reply.model} effort={effort}", flush=True)
asyncio.run(main())
CHECK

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
