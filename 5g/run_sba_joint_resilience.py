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
from sba_extended_health import assess_extended, confirmed_alarm, make_observer
from sba_runtime_fault import RUNTIME_FAULT, observe_runtime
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


def evaluate(calibration_seed, seeds, windows, normal_windows, *, compare_extended=False):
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
    cases += [("application_fault", AttackFamily.NONE, FaultFamily.NONE, False, False)]
    cases += [("mixed", a, f, False, False) for a in attacks for f in faults]
    cases += [("application_mixed", a, FaultFamily.NONE, False, False) for a in attacks]
    cases += [("suppressed_attack", a, FaultFamily.NONE, False, False) for a in attacks]
    # Keep transport visible in a separate stress panel, not the new primary panel.
    cases += [("transport_stress", AttackFamily.NONE, FaultFamily.NONE, True, False)]
    cases += [("mixed_transport_stress", a, FaultFamily.NONE, True, False) for a in attacks]
    cases += [("http500_only", AttackFamily.NONE, FaultFamily.NONE, False, False),
              ("runtime_only", AttackFamily.NONE, FaultFamily.NONE, False, False)]
    if compare_extended:
        cases += [("host_only", AttackFamily.NONE, FaultFamily.NONE, False, False),
                  ("probe_only", AttackFamily.NONE, FaultFamily.NONE, False, False)]
    rows = []
    for seed in seeds:
        for idx, (kind, attack, fault, path_fault, missing) in enumerate(cases):
            # Independent runs per family; all methods see the exact same windows.
            simulator = SemanticSbaSimulator(seed=seed)
            rng = np.random.default_rng(np.random.SeedSequence([seed, idx, 9923]))
            event_rng = np.random.default_rng(np.random.SeedSequence([seed, idx, 9924]))
            witness_rng = np.random.default_rng(np.random.SeedSequence([seed, idx, 9925]))
            extra_rng = np.random.default_rng(np.random.SeedSequence([seed, idx, 9926]))
            n = normal_windows if kind == "normal" else windows
            for i in range(n):
                context = contexts[i % len(contexts)]
                extended = {}
                observer = make_observer(extra_rng, context, extended,
                    mode=kind if kind in ("host_only", "probe_only") else "background") if compare_extended else None
                w = simulator.generate_window(i, context=context,
                    operational_observer=observer,
                    collect_health=True, fault_family=fault, attack_family=attack,
                    hidden_calls=8 if attack != AttackFamily.NONE else 0,
                    compromised_domains=[TrustDomain.SCP] if kind == "suppressed_attack" else [],
                    compromise_mode=CompromiseMode.SUPPRESS if kind == "suppressed_attack" else CompromiseMode.PASSIVE)
                # Independent link degradation is assessed on top of the original
                # model; event semantics and raw transport residuals are unchanged.
                paths, target = observe_paths(w, rng, path_fault)
                mode = ("application_failure" if kind in ("application_fault", "application_mixed")
                        else kind if kind in ("http500_only", "runtime_only") else "background")
                runtime, runtime_target = observe_runtime(w, simulator.producer_profiles,
                                                          event_rng, witness_rng, mode=mode)
                if missing:
                    w.observations = [replace(o, available=False) for o in w.observations]
                    w.producer_health = {}
                    w.transport_residuals = {}
                    paths = {}
                    runtime = {}
                    extended = {}
                before = assess(det, w, paths, runtime)
                r = assess_extended(det, w, paths, runtime, extended, baseline=before) if compare_extended else before
                truth_fault = (RUNTIME_FAULT if mode == 'application_failure' else
                               'transport_path_impairment' if path_fault else fault.value)
                rows.append(dict(seed=seed, window=i, context=w.context, scenario=kind,
                    attack=attack.value, fault=truth_fault,
                    target_path_present=target is not None, legacy=r.legacy.incident.value,
                    raw_alert=int(r.raw_alert), incident_alert=int(r.incident_alert),
                    security=r.security.value, operational=r.operational.value, state=r.state,
                    subtype_correct=int(any(f == truth_fault for _, f in r.findings)),
                    baseline_subtype_correct=int(any(f == truth_fault for _, f in before.findings)),
                    baseline_incident_alert=int(before.incident_alert),
                    baseline_raw_alert=int(before.raw_alert),
                    baseline_security=before.security.value,
                    baseline_state=before.state,
                    baseline_confirmed=int(confirmed_alarm(before)),
                    confirmed=int(confirmed_alarm(r)),
                    baseline_findings=json.dumps(before.findings),
                    findings=json.dumps(r.findings),
                    added_findings=json.dumps(sorted(set(r.findings)-set(before.findings))),
                    extended_nf_count=len(extended),
                    runtime_target_correct=int(runtime_target is not None and
                                               (runtime_target, RUNTIME_FAULT) in r.findings),
                    runtime_fault_reported=int(any(f == RUNTIME_FAULT for _, f in r.findings)),
                    path_target_correct=int(target is not None and (target[1], "transport_path_impairment") in r.findings),
                    semantic_coverage=r.semantic_coverage, health_coverage=r.health_coverage,
                    path_coverage=r.path_coverage, runtime_coverage=r.runtime_coverage, coverage_sufficient=int(r.coverage_sufficient)))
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
    fault = [r for r in rows if r["scenario"] in ("fault", "application_fault")]
    mixed = [r for r in rows if r["scenario"] in ("mixed", "application_mixed")]
    def rate(part, predicate):
        return sum(bool(predicate(r)) for r in part)/len(part) if part else None
    stress = [r for r in rows if r["scenario"] == "transport_stress"]
    mixed_stress = [r for r in rows if r["scenario"] == "mixed_transport_stress"]
    application = [r for r in fault if r["fault"] == RUNTIME_FAULT]
    controls = [r for r in rows if r["scenario"] in ("http500_only", "runtime_only")]
    by_fault = {}
    for family in sorted({r["fault"] for r in fault}):
        part = [r for r in fault if r["fault"] == family]
        by_fault[family] = dict(n=len(part), correct=sum(r["subtype_correct"] for r in part),
                                recall=rate(part, lambda r:r["subtype_correct"]))
    paired = {}
    for family in sorted({r["fault"] for r in fault}):
        part = [r for r in fault if r["fault"] == family]
        paired[family] = dict(n=len(part),
            baseline_correct=sum(r["baseline_subtype_correct"] for r in part),
            extended_correct=sum(r["subtype_correct"] for r in part),
            gained=sum(not r["baseline_subtype_correct"] and r["subtype_correct"] for r in part),
            lost=sum(r["baseline_subtype_correct"] and not r["subtype_correct"] for r in part))
    extra_controls = [r for r in rows if r["scenario"] in ("host_only", "probe_only")]
    pure = normal + attack + fault + mixed
    wrong_extra = sum(any(f != r["fault"] for _, f in json.loads(r["added_findings"])) for r in pure)
    return dict(by_seed_and_family=groups, primary_faults=by_fault,
        paired_faults=paired,
        baseline_fault_subtype_recall=rate(fault, lambda r:r["baseline_subtype_correct"]),
        baseline_mixed_joint_recall=rate(mixed, lambda r:r["baseline_state"] == "joint_security_and_fault_evidence"),
        baseline_normal_incident_fpr=rate(normal, lambda r:r["baseline_incident_alert"]),
        baseline_normal_confirmed_fpr=rate(normal, lambda r:r["baseline_confirmed"]),
        normal_confirmed_fpr=rate(normal, lambda r:r["confirmed"]),
        attack_confirmed_recall=rate(attack, lambda r:r["confirmed"]),
        baseline_attack_confirmed_recall=rate(attack, lambda r:r["baseline_confirmed"]),
        new_wrong_subtype_windows=wrong_extra,
        extra_single_witness_controls_n=len(extra_controls),
        extra_single_witness_control_new_findings=sum(bool(json.loads(r["added_findings"])) for r in extra_controls),
        raw_alert_mismatches=sum(r["baseline_raw_alert"] != r["raw_alert"] for r in rows),
        security_mismatches=sum(r["baseline_security"] != r["security"] for r in rows),
        lost_baseline_findings=sum(not set(map(tuple,json.loads(r["baseline_findings"]))).issubset(
            set(map(tuple,json.loads(r["findings"])))) for r in rows),
        application_target_recall=rate(application, lambda r:r["runtime_target_correct"]),
        application_fault_false_on_normal=rate(normal, lambda r:r["runtime_fault_reported"]),
        application_fault_false_on_single_witness_controls=rate(controls, lambda r:r["runtime_fault_reported"]),
        transport_stress_n=len(stress),
        transport_stress_subtype_recall=rate(stress, lambda r:r["subtype_correct"]),
        mixed_transport_stress_joint_recall=rate(mixed_stress, lambda r:r["state"] == "joint_security_and_fault_evidence"),
        all_faults_including_transport_recall=rate(fault+stress, lambda r:r["subtype_correct"]),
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
    p.add_argument("--calibration-seed", type=int, default=2111)
    p.add_argument("--seeds", nargs="+", type=int, default=[2129, 2137, 2141])
    p.add_argument("--windows", type=int, default=36)
    p.add_argument("--normal-windows", type=int, default=180)
    p.add_argument("--out", type=Path, default=Path("runs/sba_joint_resilience"))
    p.add_argument("--compare-extended", action="store_true")
    a = p.parse_args()
    rows = evaluate(a.calibration_seed, a.seeds, a.windows, a.normal_windows, compare_extended=a.compare_extended)
    report = summarize(rows)
    report.update(calibration_seed=a.calibration_seed, evaluation_seeds=a.seeds,
                  windows_per_case=a.windows, normal_windows=a.normal_windows,
                  compare_extended=a.compare_extended)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    with (a.out/"windows.csv").open("w", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps({k:v for k,v in report.items() if k != "by_seed_and_family"}, indent=2))
    if any(report[k] for k in ("lost_raw_alerts", "missing_called_normal", "raw_alert_mismatches",
                                "security_mismatches", "lost_baseline_findings")):
        raise SystemExit("incident evidence contract failed")


if __name__ == "__main__":
    main()
