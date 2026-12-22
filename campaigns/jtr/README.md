# Guarded join-tree runs

This campaign is opt-in. Ordinary Arbor keeps its existing tools. Guarded
runs require both `jtr_guardrails: true` and the private `ARBOR_JTR_SOCKET`.
Use a fresh checkout. Session restart, plugins and external search are
disabled here. Executor retries within a session still work.

## SoCLaaS model selection

Export `JTR_MODEL_PROFILE=flash` before submitting `run.sbatch` to pin
`deepseek-v4.1-flash` with `high` reasoning effort. The default profile
(`legacy`) retains `x-test-2` and `medium` for historical comparisons. The
alias can move. The two settings differ in requested effort as well as
model identifier. The launcher passes the selected pair to preflight,
the proxy and the Arbor CLI. The proxy rejects other pairs. Guarded
Responses calls require the configured response model ID and a completed
response or a token-limit interruption eligible for recovery.

## Explicit completion

Guarded coordinators end a normal run by calling `FinishResearch` alone.
The host requires an experiment tip, no live or running attempts, a
nonempty summary and a reason. Under `explicit-v2`, a voluntary stop for
diminishing returns, exhausted directions or a satisfied objective may
leave proposals pending. These are coordinator judgements. The audit checks
the recorded reason and exact pending IDs against the saved tree. It does
not certify that the objective was achieved. At the cap use `cycle_limit`.
Older `explicit-v1` sessions still require an empty pending frontier for an
early stop. The existing cycle count includes pruned
nodes and counts retries of one node once. A completed but unscored
attempt can still be left as `needs_retry`.

A text-only response gets up to three reminders within the turn budget.
An unresolved stall, exhausted provider recovery or exhausted coordinator
turns records an unsuccessful exit and skips final evaluation. A time
cutoff still attempts final evaluation and records `timeout`, which fails
the normal-completion audit. The audit matches new `guard.finish` and
`guard.stop` events to the tree. It also checks the last coordinator tool
events and the final call, reason and paired successful result in
`.coordinator/messages.jsonl`. A stale checkpoint fails this check.
Older sessions lack this proof and retain their original integrity checks.
This check covers the terminal exchange. It cannot establish the quality of
the scientific judgement or the completeness of earlier compacted history.

## Optional role prompts

Set `jtr_role_prompts: true` in the campaign YAML to test shorter prompts
aligned with the restricted tools. The default is false. The
`guard.baseline` event records the selection. This is a prompt intervention,
so keep results separate. The role prompts retain the idea drafting skill,
the four proposal fields and the existing experimental protocol. They use
the tool result as evidence of loading the skill, omit requests for a
private reasoning receipt and explain policy editing and scratch storage.
They give the coordinator an example of a parallel call with one node ID
per task. They display raw judge points in tree views, executor feedback
and the final report. The parallel summary counts verified scores and
the retry hint reflects the attempt limit. These display changes do not
alter the relative promotion threshold, tool permissions or judge access.

Set `jtr_executor_budget_hints: true` in the campaign YAML to test a
separate prompt intervention. The default is false. Before each parent
executor turn, Arbor shows the turn number and how many more replies
are possible. With the adjusted clock enabled it also shows approximate
seconds left under the tightest executor, shared search or allocation
limit. The value is a snapshot taken before inference. Retries can
reuse the snapshot. The last reminder explains that an executor must
return a text report to finish. The coordinator and nested assistants
receive no such reminders. Read `guard.baseline.executor_budget_hints`
and `agent.notice` events for attribution. This option adds no turns,
calls or time and never accepts an unreported measurement.

Independently, `JTR_COMPACT_SKILLS=1` enables a wire-only experiment
for guarded Responses calls. Older byte-identical `idea_drafting`
results in the same request become short references. The newest full
copy of each version, all call IDs and unrelated output remain. The
stored messages stay intact. Provider receipts record the actual shorter
input. Arbor's normal context-size estimator still sees the full history.
This option defaults to 0 and is recorded in `guard.baseline`.

## Evaluation protocol

By default the comparison uses a separate held-out judge. Set
`JTR_PROTOCOL=dev20-repeat` explicitly to reproduce the earlier 20/20
workload. The second baseline, promotion checks and final evaluation
then use the same 20 development queries, marked `dev_repeat` in the
ledger and `comparison_split` in tree metadata. In this mode the legacy
tree fields named `test_*` are repeat scores. No FrontierCS hidden
evaluation takes place. Stage only judge_staging/ with a dev-only
manifest and a workloads.sha256 file in the submission root covering
the manifest and 20 query files. The launcher verifies those hashes
and rejects a staged hidden workload or second judge.

## Who can change what

- The coordinator reads tracked source and uses Inspect for history, verified
  diffs and simple statistics. It can propose ideas, record findings, edit
  interpretations, dispatch, retry, prune, propagate and request promotion.
  It cannot run a shell, change source directly, or assign scores.
- Executors can use Write and Edit on their branch's
  `2phase_nsa/binary_plan/rewrite_policy.py`. This single-file rule and 64 KiB
  limit belong to this task. They are not generic Arbor rules.
- Bash and RunTraining run foreground commands in an offline copy in
  the shell working directory. Successful commands copy back the policy. Keep helper scripts and
  outputs in `results/` to reuse them within that attempt. Other temporary
  files disappear. A failing command does not copy back policy changes.
  Git, the judge, credentials and sibling worktrees are outside that copy.
  Grep searches literal text in tracked files.
- Evaluate measures the current committed policy on dev. The runtime owns
  Git, measurement records, both baseline scores and promotion. The latest
  successful measurement must match the final policy. A strict dev gain
  of at least 5% qualifies the best candidate in the current dispatch
  batch for a held-out check. Promotion requires strict
  improvement there and a merge tree identical to the tested tree.
  A retry of an unfinished member keeps its batch. A fresh dispatch starts
  a new comparison. Request promotion before starting another batch.
  The last call and up to 900 seconds of the 250-call, 48,000-second budget
  are reserved for the final test. The report uses this fresh result.
  The promotion comparator stays separately recorded as test_incumbent_score.

Shell stdout and agent reports are untrusted. These checks constrain
recorded actions and scores. They cannot infer every experiment inside
one shell command or verify the scientific meaning of an idea.

## Before submitting

Use a clean Arbor checkout with an editable installation in
`~/.venvs/arbor`, Git with merge-tree --write-tree, Linux Landlock,
a supported sandbox, /bin/bash and /usr/bin/python3.
The launcher expects the SoCLaaS environment file named in run.sbatch.
Set ARBOR_SOURCE to the checkout. The submission directory must contain
logs/, a clean task_repo/ at the pinned seed, and, by default, two trusted judge bundles
in judge_staging/ and judge_holdout/. Each eval_jtr.py accepts
`--repo /candidate` and emits a final JSON line with a finite numeric score.
The bundle is available read-only at /judge. Check dependencies there and
verify data separation independently. Different script hashes alone cannot
establish that the data are disjoint. Do not substitute dev for held-out.

Choose one sandbox explicitly for the compute node. The default uses
Bubblewrap with unprivileged namespaces. On NUS x86-64 set
`JTR_ISOLATION=landlock` for both preflight and submission. This mode
requires Linux Landlock ABI 3 or later and libseccomp.so.2. It permits
in-place policy writes and scratch files. System calls for networking,
changing permissions and detaching processes are denied. Landlock
restricts data access but may expose metadata such as path existence.
Use relative paths. Stage self-contained judge directories and copy query
contents with shutil.copyfile so the judge needs no chmod permission.

Run `python3 campaigns/jtr/check_isolation.py` on the target Linux system.
The launcher repeats this before model access. No isolation fallback exists.
The configured model, timing, call limits and parallelism are campaign
settings. Check the full configuration before spending compute.

## Evidence

From the checkout run `python3 campaigns/jtr/audit.py RUN_DIR JOB_ID` to
check the session, tree, judge ledger, shell receipts, saved policy bytes
and Git history. The launcher runs this check on successful exit. After
translation, append the exported graph JSON path as a third argument to
check graph coverage too. Treat any failure as incomplete evidence.
The synthetic tests exercise the audit contract, not a real benchmark.

## Source checks

The reference is [Jin et al., arXiv:2606.11926v1](https://arxiv.org/pdf/2606.11926v1).
The implementation baseline is Arbor a633f56 with the local deployment
patches in nus-baseline. The incident evidence is recorded in the sibling
research repository under trace2fix/docs/logs/2026-12-19.md.

| Evidence | Local check |
| --- | --- |
| Algorithm 2, p. 26, lines 7–20 | Refresh constraints and load idea_drafting before a batch. Require all four proposal fields. Check each new branch against the incumbent and a resumed branch against the previous attempt tip. |
| Algorithm 2, lines 22–35 | Track ancestor updates through the root. Limit held-out selection to a highest-scoring candidate. Compare like splits and keep the final test separate. |
| Tables 6 and 8, pp. 28–29 | The coordinator has typed inspection tools. Executors retain policy editing, shell tests and nested delegation. Nested tools emit events on the parent node. |
| Appendix B.4.3, p. 30 | Bind evaluation to the attempt and commit. Test a detached candidate and retry transient test failures with capped exponential backoff. |
| Trials 01, 04 and 05 | Deny coordinator-created branches, expired executor access, forged tree scores and model-edited comparators. Branch names alone cannot authorize evaluation. |

This is a task adaptation. The runtime fixes the evaluator contract,
accepts only structured scores and replaces coordinator Bash with typed
inspection. The published tool table names a separate fatal_flaw_scan
skill. This revision ships the probe and self-check inside idea_drafting.
The gate can verify tool order and field structure. It cannot verify
that the model performed a sound scientific review. The current graph
export omits the judge role and split. Keep the original ledger alongside
it and join by call number before comparing scores.

## Timing for the replacement campaign

The guarded JTR config enables `jtr_exclude_failed_waits` (Python 3.11+).
The 172,800-second executor and 45,360-second coordinator search limits
charge successful inference, tools, evaluation and other work. The 50,400
second total includes the original 5,040-second finalization reserve.
A pending response may finish across the cutoff. A late success is charged
in full and the deadline applies before the agent can act on the result.
Failed Responses calls, SDK retries, proxy retries and agent retry sleeps
are excluded. Parallel work pauses the shared clock only during overlapping
waits across all live executors. A cancelled request alone earns no refund.

The batch script sets JTR_JOB_END from Slurm with a fixed 16-hour fallback.
Search also stops in time for finalization before the five-minute signal.
Slurm always counts elapsed time. The paper counts elapsed time too, so
report raw time alongside adjusted time. Keep the same policy across arms.
Read guard.budget for each scope and guard.provider_wait for exclusions.
The budget event's `cutoff` identifies the timer that fired. A
`research_limit` consumes the adjusted budget. An `allocation_cutoff`
preserves the finalization buffer ahead of Slurm's warning. A
`cancelled` scope was interrupted without its own timer firing. A null
cutoff means that timer did not interrupt the work.
Proxy logs record elapsed time, final connection and response-header
latency in seconds. Header latency includes generation for non-streaming
responses. It cannot distinguish queue time from inference.

For slow non-streaming replies, export `JTR_RESPONSE_READ_SECONDS=900`
before submission to override only the guarded SDK's HTTP read timeout.
The default is the configured LLM timeout (300 seconds here). Preflight
keeps its 180-second timeout. An extended read can save an expensive
retry but also delays detection of a genuinely stalled upstream. A
successful long response still consumes research time. Record this
setting across study arms. The Slurm deadline remains absolute.

## Convergence in the JTR campaign

Setting `convergence.stop_after: null` disables the stop recommendation,
the associated signal file and the convergence-reached event. Earlier
warnings and the requirement to try a different approach remain active.
The coordinator can still finalize voluntarily. Unconfigured Arbor retains
the published threshold of eight consecutive non-improvements.

## Executor timeout during a judge call

A waiting executor can time out before sending a request. Once the request
is sent, the harness retains the judge lock and waits for its receipt within
the existing 930-second transport limit. A cancellation records
`guard.drain`. The harness validates the receipt and counts the judge call
before propagating cancellation. A late result cannot score the expired
attempt, apply a shell edit or trigger another agent turn. A missing or
inconsistent receipt still invalidates the run.

The executor budget event includes time spent finishing the receipt.
Use the timestamps of `guard.drain` and the matching `guard.receipt` to
identify that interval. It counts toward elapsed research time. Provider
failure credits and the Slurm deadline are unchanged.

## Native Claude text completion trial

For native Claude, set `jtr_text_completion: true` and
`jtr_executor_budget_hints: false` with the guarded role prompts. This
removes the explicit finish tool and uses Arbor's original stopping
criteria and text handling. The `text-v1` audit requires a nonempty terminal
Claude reply, a completed experiment and no active work. A progress message
can still be mistaken for completion. Inspect the final public response
and pending frontier before interpreting a short run as a voluntary stop.

### Fixed-cycle native Claude trial

Add `jtr_fixed_cycles: true` to the guarded `claude-native` text trial with
positive `max_cycles`. This selects `text-cycles-v1`. Before the cap, a
text-only turn receives a request to continue based on the live tree.
Three such prompts are allowed at each cycle count. A fourth stop at
the same count fails as stalled, even with intervening read-only tools.
At the cap, Claude may still review and promote before a nonempty text
report. The host and audit both require an exact count for normal completion.

Arbor counts non-root done, merged, pruned, failed and needs_retry nodes.
A recursive prune that would exceed the cap is rejected. This policy
cannot guarantee a particular number of successful experiments or hours
of work. The existing turn limit, timeouts, finalization reserve and
failure handling still apply.

### Default CPU placement on NUS

Both `run.sbatch` and `opus.sbatch` default to `JTR_PIN_JUDGE=1` for
single-node Landlock jobs. Request at least two physical cores.
For native Opus High export `ARBOR_SOURCE` (checkout with a sibling
`revision` file) and `CLAUDE_CONFIG_DIR` before submitting `opus.sbatch`.
Fixed-cycle stopping remains separate and requires `JTR_FIXED_CYCLES=1`. Use the same host for comparison jobs. The server
pins its children to one hardware thread. The Landlock launcher and proxy
exclude every allocated thread on that physical core. Check the masks
printed at startup. Set `JTR_PIN_JUDGE=0` only for an unpinned control. An invalid setting, insufficient
cores, missing topology or failed affinity change stops startup.

NUS denied exclusive allocation on the normal partition. Selecting a host
does not reserve the full machine. Other jobs can still share caches,
memory bandwidth and power limits. Check repeatability with an identical
saved policy before interpreting small differences. Placement leaves
scoring, judge calls and promotion criteria unchanged.

### Private dev timing records

The NUS Landlock dev20-repeat judge automatically saves each successful
call as `logs/judge_<job>.timings/<call>.json` for the known evaluator
SHA-256 in `eval_server.TIMED_DEV`. Other evaluator versions, held-out
protocols and smoke commands are excluded. The private directory stays
outside the agent mounts. Join to the ledger by job, call, policy SHA-256
and evaluator SHA-256. Never expose this directory to agents.

`phases.timing[query].durations_us` contains the original BinaryA,
CandidateA, CandidateB and BinaryB samples. Both phases retain
`matches_original`. Check correctness before comparing medians. A query
with no built plan has no timing samples. Missing records for successful
calls indicate incomplete diagnostics. Check the server error log.
No extra benchmark calls or score adjustments are made.
