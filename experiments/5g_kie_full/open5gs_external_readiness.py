"""External UDM lifecycle and TCP-readiness acquisition, not NF self-report.

Run from the experimental observer on the same host. TCP readiness is not
proof that a complete SBI procedure succeeded. No phase/experiment labels
or sidecar ground-truth file are read. Times use the same host epoch clock.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time
from open5gs_probe import tcp_probe


def invocation(unit):
    try:
        p = subprocess.run(["systemctl", "show", unit, "-p", "InvocationID",
                            "--value"], capture_output=True, text=True,
                           check=True, timeout=1)
    except (subprocess.SubprocessError, OSError):
        return None
    value = p.stdout.strip()
    return value if len(value) == 32 and all(c in "0123456789abcdef" for c in value) and value != "0"*32 else None


def collect(endpoints, output, interval=.20):
    document = json.loads(endpoints.read_text())
    candidates = [e for e in document["endpoints"]
                  if e["nf"].lower() == "udm" and e["reachable"]]
    if len(candidates) != 1:
        raise ValueError("one reachable UDM SBI endpoint required")
    target = candidates[0]
    with output.open("w", encoding="utf-8", buffering=1) as stream:
        while True:
            start = time.monotonic()
            t = time.time()
            generation = invocation("open5gs-udmd.service")
            generation_ts = time.time()
            ok, error = tcp_probe(target["address"], target["port"], .20)
            probe_ts = time.time()
            print(json.dumps(dict(nf="udm", start_ts=t, generation_ts=generation_ts,
                invocation=generation, probe_ts=probe_ts, tcp_ready=bool(ok),
                error=error)), file=stream, flush=True)
            time.sleep(max(.02, interval-(time.monotonic()-start)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoints", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    collect(a.endpoints, a.output)
