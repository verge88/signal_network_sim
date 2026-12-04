"""Synthetic producer and registry monitoring, sampled once per observation window."""
from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class ProducerHealth:
    restart_delta: int
    cpu_fraction: float
    queue_depth: int
    # Age of the oldest unapplied registry update for this producer's profile.
    registry_lag_s: float


def observe_operations(
    events: list[SbaSemanticEvent],
    producers: list[str],
    fault: FaultFamily,
    rng: np.random.Generator,
) -> dict[str, ProducerHealth]:
    """Apply a local disturbance before semantic witnesses observe the events."""
    target = str(rng.choice(producers)) if fault != FaultFamily.NONE else None
    readings = {}
    for producer in producers:
        local = fault if producer == target else FaultFamily.NONE
        severity = rng.uniform(0.35, 0.95)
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
                else:
                    event.result = "503"
            elif rng.random() < 0.004:
                event.result = "503"

        # A missing independent reading affects every scenario, including normal traffic.
        if rng.random() >= 0.08:
            readings[producer] = ProducerHealth(restarts, cpu, queue, lag)
    return readings
