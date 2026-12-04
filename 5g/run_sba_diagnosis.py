"""Evaluate event-level attack/fault attribution on independent simulation seeds."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from sba_diagnosis import Incident, diagnose
from sba_health import FaultFamily
from sba_semantic_v3 import AttackFamily, SemanticQuorumDetector, SemanticSbaSimulator


def evaluate(calibration_seed: int, seeds: list[int], windows: int, calibration_windows: int) -> dict:
    contexts = SemanticSbaSimulator.CONTROL_CONTEXTS
    if not seeds or calibration_seed in seeds or len(set(seeds)) != len(seeds):
        raise ValueError("use distinct calibration and evaluation seeds")
    if min([calibration_seed, *seeds]) < 0 or windows < 1 or calibration_windows < len(contexts):
        raise ValueError("positive window counts, nonnegative seeds and coverage of all contexts required")
    calibration = SemanticSbaSimulator(seed=calibration_seed)
    detector = SemanticQuorumDetector().fit([
        calibration.generate_window(i, context=contexts[i % len(contexts)], collect_health=True)
        for i in range(calibration_windows)
    ])
    cases = [(Incident.NORMAL, "normal", {})]
    cases += [(Incident.ATTACK, family.value, {"attack_family": family, "hidden_calls": 8})
              for family in AttackFamily if family != AttackFamily.NONE]
    cases += [(Incident.FAULT, fault.value, {"fault_family": fault})
              for fault in FaultFamily if fault != FaultFamily.NONE]

    matrix = {truth.value: {pred.value: 0 for pred in Incident} for truth in
              (Incident.NORMAL, Incident.ATTACK, Incident.FAULT)}
    rows = []
    for seed in seeds:
        simulator = SemanticSbaSimulator(seed=seed)
        for case_index, (truth, family, options) in enumerate(cases):
            predictions = Counter()
            correct_subtype = 0
            for i in range(windows):
                window_id = case_index * windows + i
                window = simulator.generate_window(window_id, context=contexts[i % len(contexts)],
                                                   collect_health=True, **options)
                result = diagnose(detector, window)
                predictions[result.incident.value] += 1
                matrix[truth.value][result.incident.value] += 1
                if result.incident == Incident.FAULT and result.findings[0][1].value == family:
                    correct_subtype += 1
            row = {"seed": seed, "family": family, "truth": truth.value, "n": windows,
                   "predicted": dict(predictions)}
            if truth == Incident.FAULT:
                row["correct_fault_subtype"] = correct_subtype
            rows.append(row)
    return {"calibration_seed": calibration_seed, "calibration_windows": calibration_windows,
            "evaluation_seeds": seeds, "windows_per_family_per_seed": windows,
            "confusion_matrix": matrix, "by_seed_and_family": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-seed", type=int, default=42)
    parser.add_argument("--calibration-windows", type=int, default=120)
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    parser.add_argument("--windows", type=int, default=24)
    parser.add_argument("--out", type=Path, default=Path("runs/sba_diagnosis/summary.json"))
    args = parser.parse_args()
    report = evaluate(args.calibration_seed, args.seeds, args.windows, args.calibration_windows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["confusion_matrix"], indent=2))


if __name__ == "__main__":
    main()
