"""Passed to python -c inside the dev judge sandbox. No access to the host logs."""

import json
import os
import sys

fd = int(sys.argv.pop(1))
os.set_inheritable(fd, False)
sys.argv.pop(0)
sys.path[0] = os.path.dirname(sys.argv[0])
import eval_jtr as judge

original = judge.run_engine
observations = {}


def observe(configs, timings, repetitions, expected, methods):
    result = original(configs, timings, repetitions, expected, methods)
    observations[configs.name] = result["queries"]
    return result


judge.run_engine = observe
status = judge.main()
if status == 0:
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(observations, stream, allow_nan=False)
    except (OSError, ValueError, TypeError):
        # The parent reports missing or incomplete telemetry outside the model channel.
        pass
raise SystemExit(status)
