"""Evaluate event-level attack/fault attribution on independent simulation seeds."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from sba_diagnosis import Incident, compare_dependency_probe, compare_overload_rules, diagnose
from sba_health import FaultFamily
from sba_semantic_v3 import AttackFamily, SemanticQuorumDetector, SemanticSbaSimulator


def evaluate(calibration_seed: int, seeds: list[int], windows: int, calibration_windows: int,
             *, compare_fixed: bool = False, compare_dependency: bool = False,
             normal_windows: int | None = None) -> dict:
    contexts = SemanticSbaSimulator.CONTROL_CONTEXTS
    if not seeds or calibration_seed in seeds or len(set(seeds)) != len(seeds):
        raise ValueError("use distinct calibration and evaluation seeds")
    if min([calibration_seed, *seeds]) < 0 or windows < 1 or calibration_windows < len(contexts):
        raise ValueError("positive window counts, nonnegative seeds and coverage of all contexts required")
    if normal_windows is not None and normal_windows < 1:
        raise ValueError("normal_windows must be positive")
    if compare_fixed and compare_dependency:
        raise ValueError("choose one paired comparison")
    compare = None
    if compare_fixed:
        compare = compare_overload_rules
    elif compare_dependency:
        compare = compare_dependency_probe
    before_key, after_key = ("fixed", "calibrated") if compare_fixed else ("previous", "current")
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
        window_id = 0
        for truth, family, options in cases:
            predictions = Counter()
            correct_subtype = 0
            n = normal_windows if truth == Incident.NORMAL and normal_windows is not None else windows
            previous_subtype = 0
            pairs = Counter()
            raw_alerts = 0
            for i in range(n):
                window = simulator.generate_window(window_id, context=contexts[i % len(contexts)],
                                                   collect_health=True, **options)
                window_id += 1
                if compare is not None:
                    previous, result = compare(detector, window)
                    pairs[(previous.incident.value, result.incident.value)] += 1
                    if previous.incident == Incident.FAULT and previous.findings[0][1].value == family:
                        previous_subtype += 1
                else:
                    result = diagnose(detector, window)
                raw_alerts += int(result.detection.alert)
                predictions[result.incident.value] += 1
                matrix[truth.value][result.incident.value] += 1
                if result.incident == Incident.FAULT and result.findings[0][1].value == family:
                    correct_subtype += 1
            row = {"seed": seed, "family": family, "truth": truth.value, "n": n,
                   "predicted": dict(predictions), "raw_alerts": raw_alerts}
            if truth == Incident.FAULT:
                row["correct_fault_subtype"] = correct_subtype
            if compare is not None:
                row["paired_decisions"] = [
                    {before_key: old, after_key: new, "n": count}
                    for (old, new), count in sorted(pairs.items())
                ]
                if truth == Incident.FAULT:
                    row[f"{before_key}_correct_fault_subtype"] = previous_subtype
            rows.append(row)
    return {"calibration_seed": calibration_seed, "calibration_windows": calibration_windows,
            "evaluation_seeds": seeds, "windows_per_family_per_seed": windows,
            "normal_windows_per_seed": normal_windows if normal_windows is not None else windows,
            "overload_baselines": {nf: {"cpu_p80": p.cpu_p80, "queue_p99": p.queue_p99}
                                   for nf, p in sorted(detector.overload_baselines.items())},
            "confusion_matrix": matrix, "by_seed_and_family": rows}


def dependency_regressions(report: dict) -> list[str]:
    """Test preservation of attack decisions and attribution of confirmed outages."""
    failures = []
    attack = Incident.ATTACK.value
    for row in report["by_seed_and_family"]:
        identity = f"seed {row['seed']}, {row['family']}"
        if row["truth"] == attack and any(
            pair["previous"] == attack and pair["current"] != attack
            for pair in row["paired_decisions"]
        ):
            failures.append(f"{identity}: a previous attack verdict was lost")
        if row["truth"] == Incident.NORMAL.value and any(
            pair["previous"] != pair["current"]
            and pair["current"] in {attack, Incident.FAULT.value}
            for pair in row["paired_decisions"]
        ):
            failures.append(f"{identity}: a new false incident was reported")
        if row["family"] == FaultFamily.DEPENDENCY_OUTAGE.value:
            if row["correct_fault_subtype"] <= row["previous_correct_fault_subtype"]:
                failures.append(f"{identity}: no gain in correct fault attribution")
            if row["predicted"].get(attack, 0):
                failures.append(f"{identity}: an outage was classified as an attack")
        elif row["truth"] == Incident.FAULT.value:
            if row["correct_fault_subtype"] < row["previous_correct_fault_subtype"]:
                failures.append(f"{identity}: fewer existing faults were correctly attributed")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-seed", type=int, default=42)
    parser.add_argument("--calibration-windows", type=int, default=120)
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    parser.add_argument("--windows", type=int, default=24)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-fixed", action="store_true", help="compare fixed and calibrated overload rules")
    comparison.add_argument("--verify-dependency", action="store_true", help="compare attribution with and without dependency evidence and enforce the regression checks")
    parser.add_argument("--normal-windows", type=int, help="override number of normal windows per seed")
    parser.add_argument("--out", type=Path, default=Path("runs/sba_diagnosis/summary.json"))
    args = parser.parse_args()
    report = evaluate(args.calibration_seed, args.seeds, args.windows, args.calibration_windows,
                      compare_fixed=args.compare_fixed, compare_dependency=args.verify_dependency,
                      normal_windows=args.normal_windows)
    if args.verify_dependency:
        report["regression_failures"] = dependency_regressions(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["confusion_matrix"], indent=2))
    if report.get("regression_failures"):
        raise SystemExit("\n".join(report["regression_failures"]))


if __name__ == "__main__":
    main()
