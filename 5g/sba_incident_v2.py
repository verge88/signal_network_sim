"""Additive, two-axis incident evidence; never overwrites the original SBA score.

A security indicator is not proof of intent. Fault support is not a security
whitelist. All inputs are observations from the current window.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import Enum
from math import isfinite

from sba_diagnosis import Diagnosis, Incident, diagnose
from sba_runtime_fault import RUNTIME_FAULT
from sba_semantic_v3 import FACT_OBSERVERS, FACT_QUORUM, SemanticFact


class SecurityState(str, Enum):
    INDICATOR = "security_indicator"
    AMBIGUOUS = "ambiguous"
    NONE = "no_indicator"


class OperationalState(str, Enum):
    CORROBORATED = "corroborated_fault"
    DEGRADED = "unattributed_degradation"
    NONE = "no_indicator"


@dataclass(frozen=True)
class PathReading:
    # Paired counters at distinct endpoints, for the same path and window.
    tx_packets: int
    rx_packets: int
    probe_sent: int
    probe_failed: int

    def supports_loss(self) -> bool:
        return (self.tx_packets >= 20 and 0 <= self.rx_packets <= self.tx_packets
                and self.probe_sent >= 5 and 0 <= self.probe_failed <= self.probe_sent
                and (self.tx_packets-self.rx_packets)/self.tx_packets >= .15
                and self.probe_failed/self.probe_sent >= .2)


@dataclass(frozen=True)
class JointDiagnosis:
    legacy: Diagnosis
    security: SecurityState
    operational: OperationalState
    findings: tuple[tuple[str, str], ...]
    semantic_coverage: float
    health_coverage: float
    path_coverage: float
    runtime_coverage: float
    coverage_sufficient: bool
    state: str

    @property
    def raw_alert(self) -> bool:
        return self.legacy.detection.alert

    @property
    def incident_alert(self) -> bool:
        # Legacy positives remain observable, including ambiguous attribution.
        return (self.raw_alert or self.security != SecurityState.NONE
                or self.operational != OperationalState.NONE)


def assess(detector, window, path_readings=None, runtime_readings=None) -> JointDiagnosis:
    original = diagnose(detector, window)
    paths = path_readings or {}
    # Count distinct available domains, not duplicate messages. A contradictory
    # vote from one domain counts as unavailable rather than a second witness.
    votes = defaultdict(lambda: defaultdict(set))
    events = {e.event_id: e for e in window.events}
    for o in window.observations:
        if o.available and o.event_id in events and o.domain in FACT_OBSERVERS.get(o.fact, ()):
            votes[(o.event_id, o.fact)][o.domain].add(bool(o.inconsistent))
    supported = set()
    observed = 0
    for eid in events:
        for fact, quorum in FACT_QUORUM.items():
            valid = [next(iter(v)) for v in votes[(eid, fact)].values() if len(v) == 1]
            observed += int(len(valid) >= quorum)
            if sum(valid) >= quorum:
                supported.add((eid, fact))
    semantic_coverage = observed / max(1, len(events)*len(FACT_QUORUM))

    health = window.producer_health or {}
    producers = {e.producer_id for e in events.values()}
    health_coverage = len(producers & set(health)) / max(1, len(producers))
    requests = Counter((e.consumer_id, e.producer_id) for e in events.values())
    failures = Counter((e.consumer_id, e.producer_id) for e in events.values()
                       if e.result in ("timeout", "502", "503", "504"))
    path_coverage = len(set(requests) & set(paths)) / max(1, len(requests))
    findings = {(nf, family.value) for nf, family in original.findings}
    path_supported = set()
    for path, count in failures.items():
        reading = paths.get(path)
        # Match the failed service path to an independent link observation.
        if (count >= 2 and count / requests[path] >= .25 and reading is not None
                and reading.supports_loss()):
            path_supported.add(path)
            findings.add((path[1], "transport_path_impairment"))

    # Repeated client-observed 500 is insufficient on its own. Match it
    # to independently collected exception statistics for the same NF/window.
    runtime = runtime_readings or {}
    runtime_coverage = len(producers & set(runtime)) / max(1, len(producers))
    nf_requests = Counter(e.producer_id for e in events.values())
    internal_errors = Counter(e.producer_id for e in events.values() if e.result == "500")
    for nf, count in internal_errors.items():
        witness = runtime.get(nf)
        if (count >= 2 and count / nf_requests[nf] >= .20 and witness is not None
                and witness.supports_failure()):
            findings.add((nf, RUNTIME_FAULT))

    lagged = {nf for nf, f in findings if f == "nrf_replica_lag"}
    non_discovery = any(f != SemanticFact.DISCOVERY for _, f in supported)
    unexplained_discovery = any(f == SemanticFact.DISCOVERY and
                                events[eid].producer_id not in lagged
                                for eid, f in supported)
    hard_raw = original.detection.fired_facts - {SemanticFact.TRANSPORT}
    if non_discovery or (unexplained_discovery and all(
            events[eid].producer_id in health for eid, f in supported
            if f == SemanticFact.DISCOVERY)):
        security = SecurityState.INDICATOR
    elif hard_raw or supported or original.detection.alert:
        security = SecurityState.AMBIGUOUS
    else:
        security = SecurityState.NONE

    if findings:
        operational = OperationalState.CORROBORATED
    else:
        counts = Counter(e.producer_id for e in events.values())
        errors = Counter(e.producer_id for e in events.values()
                         if e.result == "timeout" or
                         (len(e.result) == 3 and e.result.startswith("5")
                          and e.result.isascii() and e.result.isdecimal()))
        degraded = any(n >= 3 and n / counts[nf] >= .25 for nf, n in errors.items())
        degraded = degraded or original.reason in {
            "unexplained_service_degradation", "uncorroborated_degradation",
            "semantic_and_service_degradation",
        } and bool(errors)
        operational = OperationalState.DEGRADED if degraded else OperationalState.NONE

    transport_available = sum(isfinite(x) for x in window.transport_residuals.values()) >= 2
    coverage = (bool(events) and semantic_coverage >= .95 and health_coverage >= .8
                and transport_available)
    # Path coverage is separate: absent optional probes are not healthy probes.
    if security == SecurityState.INDICATOR and operational == OperationalState.CORROBORATED:
        state = "joint_security_and_fault_evidence"
    elif security == SecurityState.INDICATOR:
        state = "security_indicator"
    elif operational == OperationalState.CORROBORATED:
        state = "fault_supported_security_unresolved" if security == SecurityState.AMBIGUOUS else "fault_supported"
    elif operational == OperationalState.DEGRADED or security == SecurityState.AMBIGUOUS:
        state = "undetermined_incident"
    elif not coverage:
        state = "insufficient_coverage"
    else:
        state = "normal"
    return JointDiagnosis(original, security, operational, tuple(sorted(findings)),
                          semantic_coverage, health_coverage, path_coverage, runtime_coverage, coverage, state)
