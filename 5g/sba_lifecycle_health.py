"""V4 additive corroboration of lifecycle, registry and runtime faults.

Synthetic acquisition channels emit observations of a shared latent fault,
not its label. Their trust-domain independence is an experimental assumption.
A positive diagnosis is evidence of a fault mechanism, never of absence
of malicious intent. No change to V3 semantic or operational decisions.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from sba_extended_health import Count, assess_extended
from sba_health import FaultFamily
from sba_incident_v2 import OperationalState, SecurityState
from sba_runtime_fault import RUNTIME_FAULT
from sba_semantic_v3 import FACT_OBSERVERS, FACT_QUORUM, SemanticFact


@dataclass(frozen=True)
class LifecycleReading:
    # Supervisor observes process-generation replacement; external availability
    # monitor observes failed readiness checks, not the supervisor's report.
    generation_changed: bool | None = None
    readiness_failures: Count | None = None
    # Distinct primary/replica version audit and independent discovery probes.
    stale_versions: Count | None = None
    stale_discovery: Count | None = None
    # External exception trace collector and active application check.
    exception_traces: Count | None = None
    application_probe_errors: Count | None = None


def _draw(rng, rate, missing=.06):
    n = int(rng.integers(24, 65))
    c = Count(n, int(rng.binomial(n, rate)))
    return c if rng.random() >= missing else None


def make_lifecycle_observer(rng, readings, *, mode="background"):
    if mode not in {"background", "generation_only", "readiness_only",
                    "registry_audit_only", "registry_probe_only"}:
        raise ValueError("invalid lifecycle control")
    def observe(nf, local, severity):
        restart = local == FaultFamily.NF_RESTART
        lag = local == FaultFamily.NRF_REPLICA_LAG
        # Planned replacement, transient readiness failure and brief lag
        # are represented in benign windows as well as dedicated controls.
        change = bool(rng.random() < (.97 if restart else .025))
        if mode == "generation_only":
            change = True
        if rng.random() < .05:
            change = None
        ready_bg = float(rng.beta(1, 45))
        reg_bg = float(rng.beta(1, 55))
        ready = .15 + .80 * severity if restart else ready_bg
        audit = .12 + .85 * severity if lag else reg_bg
        probe = .10 + .82 * severity if lag else reg_bg
        if mode == "readiness_only" or rng.random() < .015:
            ready = max(ready, float(rng.uniform(.25, .6)))
        if mode == "registry_audit_only" or rng.random() < .015:
            audit = max(audit, float(rng.uniform(.25, .6)))
        if mode == "registry_probe_only" or rng.random() < .015:
            probe = max(probe, float(rng.uniform(.25, .6)))
        readings[nf] = LifecycleReading(change, _draw(rng, ready),
                                        _draw(rng, audit), _draw(rng, probe))
    return observe


def make_application_observer(rng, readings, *, mode="background"):
    if mode not in {"background", "trace_only", "application_probe_only"}:
        raise ValueError("invalid application control")
    def observe(nf, affected, severity):
        bg = float(rng.beta(1, 100))
        trace = .10 + .85 * severity if affected else bg
        probe = .08 + .85 * severity if affected else bg
        if mode == "trace_only" or rng.random() < .015:
            trace = max(trace, float(rng.uniform(.25, .6)))
        if mode == "application_probe_only" or rng.random() < .015:
            probe = max(probe, float(rng.uniform(.25, .6)))
        readings[nf] = replace(readings.get(nf, LifecycleReading()),
                               exception_traces=_draw(rng, trace),
                               application_probe_errors=_draw(rng, probe))
    return observe


def _supports(c, fraction=.20):
    return c is not None and c.elevated(fraction)


def discovery_quorum(window):
    """Count distinct noncontradictory trust domains per discovery event."""
    allowed = FACT_OBSERVERS[SemanticFact.DISCOVERY]
    votes = defaultdict(lambda: defaultdict(set))
    events = {e.event_id: e for e in window.events}
    for o in window.observations:
        if o.available and o.fact == SemanticFact.DISCOVERY and o.domain in allowed and o.event_id in events:
            votes[o.event_id][o.domain].add(bool(o.inconsistent))
    return Counter(events[eid].producer_id for eid, domains in votes.items()
                   if sum(v == {True} for v in domains.values()) >= FACT_QUORUM[SemanticFact.DISCOVERY])


def assess_lifecycle(detector, window, paths=None, runtime=None, extended=None,
                     lifecycle=None, *, baseline=None):
    base = baseline if baseline is not None else assess_extended(
        detector, window, paths, runtime, extended)
    findings = set(base.findings)
    requests = Counter(e.producer_id for e in window.events)
    unavailable = Counter(e.producer_id for e in window.events if e.result == "503")
    internal = Counter(e.producer_id for e in window.events if e.result == "500")
    discovery = discovery_quorum(window)
    for nf, reading in (lifecycle or {}).items():
        n = requests[nf]
        if not n:
            continue
        if (unavailable[nf] >= 2 and unavailable[nf] / n >= .15
                and reading.generation_changed is True and _supports(reading.readiness_failures)):
            findings.add((nf, FaultFamily.NF_RESTART.value))
        if (discovery[nf] >= 1 and _supports(reading.stale_versions)
                and _supports(reading.stale_discovery)):
            findings.add((nf, FaultFamily.NRF_REPLICA_LAG.value))
        if (internal[nf] >= 2 and internal[nf] / n >= .15
                and _supports(reading.exception_traces)
                and _supports(reading.application_probe_errors)):
            findings.add((nf, RUNTIME_FAULT))
    if findings == set(base.findings):
        return base
    state = ("joint_security_and_fault_evidence" if base.security == SecurityState.INDICATOR else
             "fault_supported_security_unresolved" if base.security == SecurityState.AMBIGUOUS else
             "fault_supported")
    return replace(base, findings=tuple(sorted(findings)),
                   operational=OperationalState.CORROBORATED, state=state)
