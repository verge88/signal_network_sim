"""Attribute a semantic SBA alarm using independent, same-window NF measurements."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum

from sba_health import FaultFamily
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
    detection = detector.score(window)
    hard = detection.fired_facts - {SemanticFact.TRANSPORT}
    health = window.producer_health or {}
    failures = Counter(e.producer_id for e in window.events if e.result == "503")
    degraded = {producer for producer, count in failures.items() if count >= 2}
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
    for producer, reading in sorted(health.items()):
        if producer in degraded:
            if reading.restart_delta > 0:
                findings.append((producer, FaultFamily.NF_RESTART))
            if reading.cpu_fraction >= 0.85 and reading.queue_depth >= 8:
                findings.append((producer, FaultFamily.NF_OVERLOAD))
        if producer in discovery_producers and reading.registry_lag_s >= 5:
            findings.append((producer, FaultFamily.NRF_REPLICA_LAG))

    lagged = {producer for producer, cause in findings if cause == FaultFamily.NRF_REPLICA_LAG}
    explained_failures = {producer for producer, cause in findings if cause != FaultFamily.NRF_REPLICA_LAG}
    unexplained_hard = bool(hard - {SemanticFact.DISCOVERY} or flagged_producers - lagged)
    if findings:
        if unexplained_hard or degraded - explained_failures or len(findings) > 1:
            incident, reason = Incident.UNKNOWN, "conflicting_evidence"
        else:
            incident, reason = Incident.FAULT, "corroborated_fault"
    elif hard:
        if hard == {SemanticFact.DISCOVERY} and not flagged_producers.issubset(health):
            incident, reason = Incident.UNKNOWN, "registry_witness_missing"
        elif degraded:
            incident, reason = Incident.UNKNOWN, "semantic_and_service_degradation"
        else:
            incident, reason = Incident.ATTACK, "semantic_quorum"
    elif degraded or detection.alert:
        incident, reason = Incident.UNKNOWN, "uncorroborated_degradation"
    elif not health or not any(o.available for o in window.observations):
        incident, reason = Incident.UNKNOWN, "insufficient_coverage"
    else:
        incident, reason = Incident.NORMAL, "no_incident_evidence"
    return Diagnosis(incident, detection, tuple(findings), reason)
