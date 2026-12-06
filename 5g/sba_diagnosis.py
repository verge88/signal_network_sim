"""Attribute a semantic SBA alarm using independent, same-window NF measurements."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from collections.abc import Mapping

from sba_health import DEPENDENCY_FAILURE_RESULTS, FaultFamily, OverloadBaseline
from sba_semantic_v3 import FACT_QUORUM, DetectionResult, SemanticFact, SemanticQuorumDetector, SemanticWindow


class Incident(str, Enum):
    NORMAL = "normal"
    ATTACK = "attack_suspected"
    FAULT = "technical_fault"
    UNKNOWN = "undetermined"


@dataclass(frozen=True)
class Diagnosis:
    incident: Incident
    # Keep raw quorum/transport evidence available even when attribution abstains.
    detection: DetectionResult
    findings: tuple[tuple[str, FaultFamily], ...]
    reason: str


def diagnose(detector: SemanticQuorumDetector, window: SemanticWindow) -> Diagnosis:
    return _attribute(window, detector.score(window), getattr(detector, "overload_baselines", {}))


def compare_overload_rules(
    detector: SemanticQuorumDetector, window: SemanticWindow
) -> tuple[Diagnosis, Diagnosis]:
    """Score the window once, then return fixed-rule and calibrated diagnoses."""
    detection = detector.score(window)
    return _attribute(window, detection, {}), _attribute(window, detection, detector.overload_baselines)


def compare_service_degradation(
    detector: SemanticQuorumDetector, window: SemanticWindow
) -> tuple[Diagnosis, Diagnosis]:
    """Compare attribution before and after adding generic service failure evidence."""
    detection = detector.score(window)
    baselines = detector.overload_baselines
    return (
        _attribute(window, detection, baselines, detect_other_failures=False),
        _attribute(window, detection, baselines),
    )


def compare_dependency_probe(
    detector: SemanticQuorumDetector, window: SemanticWindow
) -> tuple[Diagnosis, Diagnosis]:
    """Evaluate the same traffic and semantic score with and without the probe rule."""
    detection = detector.score(window)
    baselines = detector.overload_baselines
    return (
        _attribute(window, detection, baselines, use_dependency_probe=False),
        _attribute(window, detection, baselines),
    )


def _attribute(
    window: SemanticWindow, detection: DetectionResult, baselines: Mapping[str, OverloadBaseline],
    *, detect_other_failures: bool = True, use_dependency_probe: bool = True,
) -> Diagnosis:
    hard = detection.fired_facts - {SemanticFact.TRANSPORT}
    health = window.producer_health or {}
    failures = Counter(e.producer_id for e in window.events if e.result == "503")
    requests = Counter(e.producer_id for e in window.events)
    degraded = {producer for producer, count in failures.items() if count >= 2}
    other_failures: Counter[str] = Counter()
    if detect_other_failures:
        other_failures = Counter(
            e.producer_id for e in window.events
            if e.result == "timeout"
            or (len(e.result) == 3 and e.result.startswith("5")
                and e.result.isascii() and e.result.isdecimal() and e.result != "503")
        )
    dependency_failures: Counter[str] = Counter()
    if use_dependency_probe and any(r.dependency_probe_failed is True for r in health.values()):
        dependency_failures = Counter(
            e.producer_id for e in window.events if e.result in DEPENDENCY_FAILURE_RESULTS
        )
    flagged = set(detection.fired_event_ids)
    flagged_producers = {e.producer_id for e in window.events if e.event_id in flagged}
    discovery_producers = set()
    if hard == {SemanticFact.DISCOVERY}:
        discovery_producers = flagged_producers
    elif SemanticFact.DISCOVERY in hard:
        for event in window.events:
            if event.event_id in flagged:
                votes = window.observations_for(SemanticFact.DISCOVERY, event.event_id)
                if sum(o.inconsistent for o in votes) >= FACT_QUORUM[SemanticFact.DISCOVERY]:
                    discovery_producers.add(event.producer_id)
    findings = []
    confirmed_dependencies = set()
    for producer, reading in sorted(health.items()):
        service_failures_explained = False
        if producer in degraded:
            if reading.restart_delta > 0:
                findings.append((producer, FaultFamily.NF_RESTART))
                service_failures_explained = True
            fixed_overload = reading.cpu_fraction >= 0.85 and reading.queue_depth >= 8
            baseline = baselines.get(producer)
            relative_overload = (
                baseline is not None
                and failures[producer] >= 3
                and failures[producer] / requests[producer] >= 0.25
                and reading.cpu_fraction >= baseline.cpu_p80
                and reading.queue_depth > baseline.queue_p99
            )
            if fixed_overload or relative_overload:
                findings.append((producer, FaultFamily.NF_OVERLOAD))
                service_failures_explained = True
        if producer in discovery_producers and reading.registry_lag_s >= 5:
            findings.append((producer, FaultFamily.NRF_REPLICA_LAG))
        dependency_count = dependency_failures[producer]
        # A 503 already explained by local evidence cannot corroborate a second cause.
        if service_failures_explained:
            dependency_count -= failures[producer]
        if (reading.dependency_probe_failed is True and dependency_count >= 3
                and dependency_count / requests[producer] >= 0.25):
            findings.append((producer, FaultFamily.DEPENDENCY_OUTAGE))
            confirmed_dependencies.add(producer)

    # Count unexplained errors even if a separate dependency failure was confirmed on this NF.
    if detect_other_failures:
        for producer in confirmed_dependencies:
            other_failures[producer] -= dependency_failures[producer] - failures[producer]
    other_degraded = {
        producer for producer, count in other_failures.items()
        if count >= 3 and count / requests[producer] >= 0.25
    }

    lagged = {producer for producer, cause in findings if cause == FaultFamily.NRF_REPLICA_LAG}
    explained_failures = {producer for producer, cause in findings if cause != FaultFamily.NRF_REPLICA_LAG}
    unexplained_hard = bool(hard - {SemanticFact.DISCOVERY} or flagged_producers - lagged)
    if findings:
        if unexplained_hard or degraded - explained_failures or other_degraded or len(findings) > 1:
            incident, reason = Incident.UNKNOWN, "conflicting_evidence"
        else:
            incident, reason = Incident.FAULT, "corroborated_fault"
    elif hard:
        if hard == {SemanticFact.DISCOVERY} and not flagged_producers.issubset(health):
            incident, reason = Incident.UNKNOWN, "registry_witness_missing"
        elif degraded or other_degraded:
            incident, reason = Incident.UNKNOWN, "semantic_and_service_degradation"
        else:
            incident, reason = Incident.ATTACK, "semantic_quorum"
    elif other_degraded:
        incident, reason = Incident.UNKNOWN, "unexplained_service_degradation"
    elif degraded or detection.alert:
        incident, reason = Incident.UNKNOWN, "uncorroborated_degradation"
    elif not health or not any(o.available for o in window.observations):
        incident, reason = Incident.UNKNOWN, "insufficient_coverage"
    else:
        incident, reason = Incident.NORMAL, "no_incident_evidence"
    return Diagnosis(incident, detection, tuple(findings), reason)
