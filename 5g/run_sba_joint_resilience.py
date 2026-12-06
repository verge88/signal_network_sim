"""Predeclared synthetic, paired evaluation of additive 5G incident diagnosis."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from sba_health import FaultFamily
from sba_incident_v2 import OperationalState, PathReading, SecurityState, assess
from sba_semantic_v3 import AttackFamily, CompromiseMode, SemanticQuorumDetector, SemanticSbaSimulator, TrustDomain


def observe_paths(window, rng, impairment=False, severity=None):
    """Simulate paired link counters and active probes independently of the
    semantic witness stream; also model benign transient loss and missing probes.
    Scenario selection is used by the generator only, never by assess().
    """
    counts = Counter((e.consumer_id, e.producer_id) for e in window.events)
    eligible = sorted(p for p, n in counts.items() if n >= 2)
    target = eligible[int(rng.integers(len(eligible)))] if impairment and eligible else None
    loss = float(rng.uniform(.25, .75) if severity is None else severity)
    readings = {}
    for path in sorted(counts):
        rate = loss if path == target else float(rng.beta(1, 80))
        # Counters, probe and client outcomes are independent conditional draws.
        tx = int(rng.integers(30, 101))
        rx = tx - int(rng.binomial(tx, rate))
        failed = int(rng.binomial(10, rate))
        if rng.random() >= .12:
            readings[path] = PathReading(tx, rx, 10, failed)
        for e in window.events:
            if (e.consumer_id, e.producer_id) == path and e.result == "200" and rng.random() < rate:
                e.result = "timeout"
    return readings, target


def evaluate(calibration_seed, seeds, windows, normal_windows):
    if (not seeds or calibration_seed in seeds or len(set(seeds)) != len(seeds)
            or min(calibration_seed, *seeds) < 0 or min(windows, normal_windows) < 1):
        raise ValueError("distinct nonnegative seeds and positive counts required")
    contexts = SemanticSbaSimulator.CONTROL_CONTEXTS
    sim = SemanticSbaSimulator(seed=calibration_seed)
    det = SemanticQuorumDetector().fit([
        sim.generate_window(i, context=contexts[i % len(contexts)], collect_health=True)
        for i in range(240)
    ])
    attacks = [a for a in AttackFamily if a != AttackFamily.NONE]
    faults = [f for f in FaultFamily if f != FaultFamily.NONE]
    cases = [("normal", AttackFamily.NONE, FaultFamily.NONE, False, False),
             ("missing_observers", AttackFamily.NONE, FaultFamily.NONE, False, True)]
    cases += [("attack", a, FaultFamily.NONE, False, False) for a in attacks]
    cases += [("fault", AttackFamily.NONE, f, False, False) for f in faults]
    cases += [("fault", AttackFamily.NONE, FaultFamily.NONE, True, False)]
    cases += [("mixed", a, f, False, False) for a in attacks for f in faults]
    cases += [("mixed", a, FaultFamily.NONE, True, False) for a in attacks]
    cases += [("suppressed_attack", a, FaultFamily.NONE, False, False) for a in attacks]
    rows = []
    for seed in seeds:
        for idx, (kind, attack, fault, path_fault, missing) in enumerate(cases):
            # Independent runs per family; all methods see the exact same windows.
            simulator = SemanticSbaSimulator(seed=seed)
            rng = np.random.default_rng(np.random.SeedSequence([seed, idx, 9923]))
            n = normal_windows if kind == "normal" else windows
            for i in range(n):
                w = simulator.generate_window(i, context=contexts[i % len(contexts)],
                    collect_health=True, fault_family=fault, attack_family=attack,
                    hidden_calls=8 if attack != AttackFamily.NONE else 0,
                    compromised_domains=[TrustDomain.SCP] if kind == "suppressed_attack" else [],
                    compromise_mode=CompromiseMode.SUPPRESS if kind == "suppressed_attack" else CompromiseMode.PASSIVE)
                # Independent link degradation is assessed on top of the original
                # model; event semantics and raw transport residuals are unchanged.
                paths, target = observe_paths(w, rng, path_fault)
                if missing:
                    w.observations = [replace(o, available=False) for o in w.observations]
                    w.producer_health = {}
                    w.transport_residuals = {}
                    paths = {}
                r = assess(det, w, paths)
                rows.append(dict(seed=seed, window=i, context=w.context, scenario=kind,
                    attack=attack.value, fault="transport_path_impairment" if path_fault else fault.value,
                    target_path_present=target is not None, legacy=r.legacy.incident.value,
                    raw_alert=int(r.raw_alert), incident_alert=int(r.incident_alert),
                    security=r.security.value, operational=r.operational.value, state=r.state,
                    subtype_correct=int(any(f == ("transport_path_impairment" if path_fault else fault.value)
                                            for _, f in r.findings)),
                    path_target_correct=int(target is not None and (target[1], "transport_path_impairment") in r.findings),
                    semantic_coverage=r.semantic_coverage, health_coverage=r.health_coverage,
                    path_coverage=r.path_coverage, coverage_sufficient=int(r.coverage_sufficient)))
    return rows


def summarize(rows):
    groups = {}
    for key in sorted({(r["seed"], r["scenario"], r["attack"], r["fault"]) for r in rows}):
        part = [r for r in rows if (r["seed"], r["scenario"], r["attack"], r["fault"]) == key]
        n = len(part)
        groups["/".join(map(str, key))] = dict(n=n,
            raw_alert_rate=sum(r["raw_alert"] for r in part)/n,
            incident_alert_rate=sum(r["incident_alert"] for r in part)/n,
            security_indicator_rate=sum(r["security"] == SecurityState.INDICATOR.value for r in part)/n,
            fault_support_rate=sum(r["operational"] == OperationalState.CORROBORATED.value for r in part)/n,
            subtype_recall=sum(r["subtype_correct"] for r in part)/n,
            path_target_recall=sum(r["path_target_correct"] for r in part)/n,
            coverage_rate=sum(r["coverage_sufficient"] for r in part)/n,
            states=dict(Counter(r["state"] for r in part)),
            legacy_to_joint=dict(Counter(r["legacy"]+" -> "+r["state"] for r in part)))
    normal = [r for r in rows if r["scenario"] == "normal"]
    missing = [r for r in rows if r["scenario"] == "missing_observers"]
    attack = [r for r in rows if r["scenario"] in ("attack", "suppressed_attack")]
    fault = [r for r in rows if r["scenario"] == "fault"]
    mixed = [r for r in rows if r["scenario"] == "mixed"]
    def rate(part, predicate):
        return sum(bool(predicate(r)) for r in part)/len(part) if part else None
    return dict(by_seed_and_family=groups,
        normal_raw_fpr=rate(normal, lambda r:r["raw_alert"]),
        normal_incident_fpr=rate(normal, lambda r:r["incident_alert"]),
        attack_raw_recall=rate(attack, lambda r:r["raw_alert"]),
        attack_incident_recall=rate(attack, lambda r:r["incident_alert"]),
        attack_indicator_recall=rate(attack, lambda r:r["security"] == SecurityState.INDICATOR.value),
        pure_fault_security_indicator_rate=rate(fault, lambda r:r["security"] == SecurityState.INDICATOR.value),
        fault_subtype_recall=rate(fault, lambda r:r["subtype_correct"]),
        mixed_joint_recall=rate(mixed, lambda r:r["state"] == "joint_security_and_fault_evidence"),
        lost_raw_alerts=sum(r["raw_alert"] and not r["incident_alert"] for r in rows),
        missing_called_normal=sum(r["state"] == "normal" for r in missing),
        # These are deterministic contracts, not statistical success claims.
        scientific_success_claim=False, evaluation_type="synthetic_only")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration-seed", type=int, default=1907)
    p.add_argument("--seeds", nargs="+", type=int, default=[1913, 1931, 1951])
    p.add_argument("--windows", type=int, default=12)
    p.add_argument("--normal-windows", type=int, default=120)
    p.add_argument("--out", type=Path, default=Path("runs/sba_joint_resilience"))
    a = p.parse_args()
    rows = evaluate(a.calibration_seed, a.seeds, a.windows, a.normal_windows)
    report = summarize(rows)
    report.update(calibration_seed=a.calibration_seed, evaluation_seeds=a.seeds,
                  windows_per_case=a.windows, normal_windows=a.normal_windows)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    with (a.out/"windows.csv").open("w", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps({k:v for k,v in report.items() if k != "by_seed_and_family"}, indent=2))
    if report["lost_raw_alerts"] or report["missing_called_normal"]:
        raise SystemExit("incident evidence contract failed")


if __name__ == "__main__":
    main()
