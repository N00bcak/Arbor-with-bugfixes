# Guarded join-tree runs

This campaign is opt-in. Ordinary Arbor keeps its existing tools. Guarded
runs require both `jtr_guardrails: true` and the private `ARBOR_JTR_SOCKET`.
Use a fresh checkout. Session restart, plugins and external search are
disabled here. Executor retries within a session still work.

## Who can change what

- The coordinator reads tracked source and uses Inspect for history, verified
  diffs and simple statistics. It can propose ideas, record findings, edit
  interpretations, dispatch, retry, prune, propagate and request promotion.
  It cannot run a shell, change source directly, or assign scores.
- Executors can use Write and Edit on their branch's
  `2phase_nsa/binary_plan/rewrite_policy.py`. This single-file rule and 64 KiB
  limit belong to this task. They are not generic Arbor rules.
- Bash and RunTraining run foreground commands in an offline copy at
  `/work`. Successful commands copy back the policy. Keep helper scripts and
  outputs in `results/` to reuse them within that attempt. Other temporary
  files disappear. A failing command does not copy back policy changes.
  Git, the judge, credentials and sibling worktrees are outside that copy.
  Grep searches literal text in tracked files.
- Evaluate measures the current committed policy on dev. The runtime owns
  Git, measurement records, both baseline scores and promotion. The latest
  successful measurement must match the final policy. A strict dev gain
  of at least 5% qualifies for a held-out check. Promotion requires strict
  improvement there and a merge tree identical to the tested tree.

Shell stdout and agent reports are untrusted. These checks constrain
recorded actions and scores. They cannot infer every experiment inside
one shell command or verify the scientific meaning of an idea.

## Before submitting

Use a clean Arbor checkout with an editable installation in
`~/.venvs/arbor`, Git with merge-tree --write-tree, Linux Landlock,
Bubblewrap with unprivileged user namespaces, /bin/bash and /usr/bin/python3.
The launcher expects the SoCLaaS environment file named in run.sbatch.
Set ARBOR_SOURCE to the checkout. The submission directory must contain
logs/, a clean task_repo/ at the pinned seed, and two trusted judge bundles
in judge_staging/ and judge_holdout/. Each eval_jtr.py accepts
`--repo /candidate` and emits a final JSON line with a finite numeric score.
The bundle is available read-only at /judge. Check dependencies there and
verify data separation independently. Different script hashes alone cannot
establish that the data are disjoint. Do not substitute dev for held-out.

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
