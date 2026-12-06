"""Additional synthetic operational evidence with separate availability.

The generator observes shared latent fault intensity but emits only noisy
counters. No ground-truth labels or severity are passed to assess_extended.
An independently collected host channel and an active dependency channel
are assumptions to validate on a real testbed, not established independence.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

from sba_health import DEPENDENCY_FAILURE_RESULTS, FaultFamily
from sba_incident_v2 import OperationalState, SecurityState, assess


@dataclass(frozen=True)
class Count:
    total: int
    bad: int

    def elevated(self, fraction: float, minimum: int = 3) -> bool:
        return (self.total >= 12 and minimum <= self.bad <= self.total
                and self.bad / self.total >= fraction)


@dataclass(frozen=True)
class ExtendedReading:
    scheduler_delay: Count | None = None
    admission_reject: Count | None = None
    dependency_rpc_failure: Count | None = None
    active_probe_failure: Count | None = None


def make_observer(rng, context, readings, *, mode="background"):
    """Generator-only callback, using independent draws and explicit missingness.

    Normal peak and scale-in have heavier resource tails; brief operational
    disturbances are possible in every context. Single-witness controls
    deliberately stress only one channel without changing service events.
    """
    if mode not in {"background", "host_only", "probe_only"}:
        raise ValueError("unknown control")
    def draw(rate, missing=.06):
        n = int(rng.integers(24, 65))
        count = Count(n, int(rng.binomial(n, rate)))
        return count if rng.random() >= missing else None

    def observer(nf, local, severity):
        busy = context in {"diurnal_peak", "scale_in"}
        host_bg = float(rng.beta(2, 35 if busy else 65))
        dep_bg = float(rng.beta(1, 65))
        # Non-fault bursts are not forbidden: resource saturation or downstream
        # probe problems alone should not be classified as a fault.
        delay = min(.95, .20 + .75 * severity) if local == FaultFamily.NF_OVERLOAD else host_bg
        rejected = .08 + .75 * severity if local == FaultFamily.NF_OVERLOAD else host_bg * .5
        rpc = .12 + .80 * severity if local == FaultFamily.DEPENDENCY_OUTAGE else dep_bg
        probe = .10 + .82 * severity if local == FaultFamily.DEPENDENCY_OUTAGE else dep_bg
        if mode == "host_only" or rng.random() < .015:
            delay = max(delay, float(rng.uniform(.25, .65)))
        if mode == "probe_only" or rng.random() < .015:
            probe = max(probe, float(rng.uniform(.25, .65)))
        readings[nf] = ExtendedReading(draw(delay), draw(rejected), draw(rpc), draw(probe))
    return observer


def _elevated(count, fraction):
    return count is not None and count.elevated(fraction)


def assess_extended(detector, window, paths=None, runtime=None, extended=None, *, baseline=None):
    """Add corroborated findings; preserve the exact previous raw/legacy result."""
    base = baseline if baseline is not None else assess(detector, window, paths, runtime)
    findings = set(base.findings)
    requests = Counter(e.producer_id for e in window.events)
    unavailable = Counter(e.producer_id for e in window.events if e.result == "503")
    failed = Counter(e.producer_id for e in window.events if e.result in DEPENDENCY_FAILURE_RESULTS)
    for nf, reading in (extended or {}).items():
        n = requests[nf]
        if not n:
            continue
        if (unavailable[nf] >= 2 and unavailable[nf] / n >= .20
                and _elevated(reading.scheduler_delay, .20)
                and _elevated(reading.admission_reject, .15)):
            findings.add((nf, FaultFamily.NF_OVERLOAD.value))
        # Do not reuse local 503 symptoms for an unrelated dependency.
        local = any((nf, f.value) in findings for f in (FaultFamily.NF_OVERLOAD, FaultFamily.NF_RESTART))
        count = failed[nf] - unavailable[nf] if local else failed[nf]
        if (count >= 2 and count / n >= .20
                and _elevated(reading.dependency_rpc_failure, .20)
                and _elevated(reading.active_probe_failure, .20)):
            findings.add((nf, FaultFamily.DEPENDENCY_OUTAGE.value))
    if findings == set(base.findings):
        return base
    state = ("joint_security_and_fault_evidence" if base.security == SecurityState.INDICATOR else
             "fault_supported_security_unresolved" if base.security == SecurityState.AMBIGUOUS else
             "fault_supported")
    return replace(base, findings=tuple(sorted(findings)), operational=OperationalState.CORROBORATED,
                   state=state)


def confirmed_alarm(result):
    """Separate dispatch tier, NOT replacement for all raw/uncertain alerts."""
    return (result.security == SecurityState.INDICATOR or
            result.operational == OperationalState.CORROBORATED)
