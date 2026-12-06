"""Synthetic application-handler failures and independent runtime telemetry.

Client-side HTTP outcomes and externally collected process exception metrics
are conditionally independent samples of a shared failure intensity. This
models evidence, not proof of intent or a real Open5GS acquisition.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


RUNTIME_FAULT = "nf_application_processing_failure"


@dataclass(frozen=True)
class RuntimeReading:
    handled_requests: int
    unhandled_exceptions: int

    def supports_failure(self) -> bool:
        return (self.handled_requests >= 12
                and 3 <= self.unhandled_exceptions <= self.handled_requests
                and self.unhandled_exceptions / self.handled_requests >= .15)


def observe_runtime(window, producers, event_rng, witness_rng, *, mode="background", observer=None):
    """Generate separate client observations and runtime samples for each NF.

    The external collector is modeled as outside the monitored NF's reporting
    trust domain; missing telemetry, background exceptions and low-intensity
    failures are retained. The scenario and target are evaluation truth only.
    Controls isolate client failures from runtime failures and vice versa.
    """
    if mode not in {"background", "application_failure", "http500_only", "runtime_only"}:
        raise ValueError("invalid runtime scenario")
    producers = sorted(producers)
    target = str(event_rng.choice(producers)) if mode != "background" and producers else None
    severity = float(event_rng.uniform(.35, .85))
    readings = {}
    for producer in producers:
        background = float(event_rng.beta(1, 150))
        affected = producer == target
        client_rate = severity if affected and mode in {"application_failure", "http500_only"} else background
        runtime_rate = severity if affected and mode in {"application_failure", "runtime_only"} else background
        if observer is not None:
            observer(producer, affected and mode == "application_failure", severity)
        for e in window.events:
            if e.producer_id == producer and e.result == "200" and event_rng.random() < client_rate:
                e.result = "500"
        handled = int(witness_rng.integers(24, 65))
        exceptions = int(witness_rng.binomial(handled, runtime_rate))
        if witness_rng.random() >= .08:
            readings[producer] = RuntimeReading(handled, exceptions)
    return readings, target
