"""Synthetic producer and registry monitoring, sampled once per observation window."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sba_semantic_v3 import SbaSemanticEvent


class FaultFamily(str, Enum):
    NONE = "none"
    NF_RESTART = "nf_restart"
    NF_OVERLOAD = "nf_overload"
    NRF_REPLICA_LAG = "nrf_replica_lag"
    DEPENDENCY_OUTAGE = "dependency_outage"


DEPENDENCY_FAILURE_RESULTS = frozenset({"502", "503", "504", "timeout"})


@dataclass(frozen=True)
class ProducerHealth:
    restart_delta: int
    cpu_fraction: float
    queue_depth: int
    # Age of the oldest unapplied registry update for this producer's profile.
    registry_lag_s: float
    # Independent probe of the dependency serving this NF. None means unavailable.
    dependency_probe_failed: bool | None = None


@dataclass(frozen=True)
class OverloadBaseline:
    cpu_p80: float
    queue_p99: int


def fit_overload_baselines(
    windows: Iterable[Mapping[str, ProducerHealth]],
) -> dict[str, OverloadBaseline]:
    readings = defaultdict(list)
    for window in windows:
        for producer, health in window.items():
            if 0 <= health.cpu_fraction <= 1 and np.isfinite(health.queue_depth) and health.queue_depth >= 0:
                readings[producer].append(health)

    profiles = {}
    for producer, samples in readings.items():
        # Require at least one hundred observations for a per-NF 99th percentile.
        if len(samples) >= 100:
            cpu = np.quantile([s.cpu_fraction for s in samples], 0.80, method="higher")
            queue = np.quantile([s.queue_depth for s in samples], 0.99, method="higher")
            profiles[producer] = OverloadBaseline(float(cpu), int(queue))
    return profiles


def observe_operations(
    events: list[SbaSemanticEvent],
    producers: list[str],
    fault: FaultFamily,
    rng: np.random.Generator,
    probe_rng: np.random.Generator,
    observer=None,
) -> dict[str, ProducerHealth]:
    """Apply a local disturbance before semantic witnesses observe the events."""
    target = str(rng.choice(producers)) if fault != FaultFamily.NONE else None
    readings = {}
    for producer in producers:
        local = fault if producer == target else FaultFamily.NONE
        severity = rng.uniform(0.35, 0.95)
        # Optional simulator-only acquisition; never enters the detector as truth.
        if observer is not None:
            observer(producer, local, float(severity))
        # Background includes busy healthy NFs, ordinary restarts and brief replica lag.
        restarts = int(local == FaultFamily.NF_RESTART or rng.random() < 0.015)
        cpu = rng.uniform(0.15, 0.93)
        queue = int(rng.poisson(2))
        lag = rng.exponential(0.7)
        if local == FaultFamily.NF_OVERLOAD:
            cpu = min(1.0, 0.65 + 0.40 * severity + rng.normal(0, 0.025))
            queue += int(rng.poisson(18 * severity))
        if local == FaultFamily.NRF_REPLICA_LAG:
            lag += 12 * severity + rng.exponential(1)

        for event in events:
            if event.producer_id != producer:
                continue
            if local != FaultFamily.NONE and rng.random() < severity:
                if local == FaultFamily.NRF_REPLICA_LAG:
                    event.discovered_producer_id = f"{producer}-previous"
                elif local == FaultFamily.DEPENDENCY_OUTAGE:
                    event.result = str(rng.choice(("503", "504", "timeout")))
                else:
                    event.result = "503"
            elif rng.random() < 0.004:
                event.result = "503"

        # A missing independent reading affects every scenario, including normal traffic.
        if rng.random() >= 0.08:
            readings[producer] = ProducerHealth(restarts, cpu, queue, lag)

    # Probe availability and result use a separate stream from service outcomes.
    for producer, health in readings.items():
        if probe_rng.random() >= 0.08:
            outage = fault == FaultFamily.DEPENDENCY_OUTAGE and producer == target
            failed = bool(probe_rng.random() < (0.92 if outage else 0.02))
            readings[producer] = replace(health, dependency_probe_failed=failed)
    return readings
