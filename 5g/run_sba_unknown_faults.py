"""Paired evaluation with synthetic fault families absent from detector calibration."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from sba_diagnosis import Incident, compare_service_degradation
from sba_health import FaultFamily
from sba_semantic_v3 import SemanticQuorumDetector, SemanticSbaSimulator, SemanticWindow

# These labels are used only by the evaluation generator and report.
HELD_OUT = {
    "database_failure": "500",
    "dependency_connection_timeout": "timeout",
    "gateway_timeout": "504",
    "dependency_unavailable": "503",
}


def apply_held_out_fault(
    window: SemanticWindow, producers: list[str], result: str, rng: np.random.Generator
) -> None:
    producer = rng.choice(producers)
    severity = rng.uniform(0.35, 0.95)
    for event in window.events:
        if event.producer_id == producer and rng.random() < severity:
            event.result = result


def evaluate(calibration_seed: int, seeds: list[int], windows: int, normal_windows: int) -> dict:
    if (not seeds or calibration_seed in seeds or len(set(seeds)) != len(seeds)
            or min(calibration_seed, *seeds) < 0 or min(windows, normal_windows) < 1):
        raise ValueError("use distinct nonnegative seeds and positive window counts")

    contexts = SemanticSbaSimulator.CONTROL_CONTEXTS
    calibration_count = 180
    sim = SemanticSbaSimulator(seed=calibration_seed)
    detector = SemanticQuorumDetector().fit([
        sim.generate_window(i, context=contexts[i % len(contexts)], collect_health=True)
        for i in range(calibration_count)
    ])
    cases = [(name, "held_out", FaultFamily.NONE) for name in HELD_OUT]
    legacy_faults = (FaultFamily.NF_RESTART, FaultFamily.NF_OVERLOAD, FaultFamily.NRF_REPLICA_LAG)
    cases += [(fault.value, "known_fault", fault) for fault in legacy_faults]
    cases += [("normal", "control", FaultFamily.NONE), ("isolated_errors", "control", FaultFamily.NONE)]
    cases.append((FaultFamily.DEPENDENCY_OUTAGE.value, "known_fault", FaultFamily.DEPENDENCY_OUTAGE))

    rows = []
    for seed in seeds:
        for index, (family, role, fault) in enumerate(cases):
            simulator = SemanticSbaSimulator(seed=seed)
            rng = np.random.default_rng(np.random.SeedSequence([seed, index, 530]))
            producers = sorted(simulator.producer_profiles)
            count = normal_windows if role == "control" else windows
            decisions = Counter()
            new_reasons = Counter()
            known_diagnoses = Counter()
            for i in range(count):
                window = simulator.generate_window(i, context=contexts[i % len(contexts)],
                                                   collect_health=True, fault_family=fault)
                if role == "held_out":
                    apply_held_out_fault(window, producers, HELD_OUT[family], rng)
                elif family == "isolated_errors" and window.events:
                    # At most two additional failures globally, even at low traffic.
                    selected = rng.choice(len(window.events), min(2, len(window.events)), replace=False)
                    for j in selected:
                        window.events[j].result = rng.choice(["500", "502", "504", "timeout"])

                previous, current = compare_service_degradation(detector, window)
                decisions[(previous.incident.value, current.incident.value)] += 1
                new_reasons[current.reason] += 1
                if current.incident == Incident.FAULT:
                    known_diagnoses[current.findings[0][1].value] += 1
            rows.append({
                "seed": seed, "family": family, "role": role, "windows": count,
                "paired_decisions": [
                    {"previous": old, "current": new, "count": n}
                    for (old, new), n in sorted(decisions.items())
                ],
                "current_reasons": dict(sorted(new_reasons.items())),
                "current_known_diagnoses": dict(sorted(known_diagnoses.items())),
            })
    return {
        "calibration_seed": calibration_seed,
        "calibration_windows": calibration_count,
        "evaluation_seeds": seeds,
        "by_seed_and_family": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-seed", type=int, default=97)
    parser.add_argument("--seeds", nargs="+", type=int, default=[811, 907, 1009, 1103, 1201])
    parser.add_argument("--windows", type=int, default=24)
    parser.add_argument("--normal-windows", type=int, default=120)
    parser.add_argument("--out", type=Path, default=Path("runs/sba_unknown_faults/summary.json"))
    args = parser.parse_args()
    report = evaluate(args.calibration_seed, args.seeds, args.windows, args.normal_windows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    totals = {}
    for row in report["by_seed_and_family"]:
        totals.setdefault(row["family"], Counter()).update({
            (pair["previous"], pair["current"]): pair["count"] for pair in row["paired_decisions"]
        })
    for family, pairs in totals.items():
        changes = ", ".join(f"{old} -> {new}: {n}" for (old, new), n in sorted(pairs.items()))
        print(f"{family}: {changes}")


if __name__ == "__main__":
    main()
