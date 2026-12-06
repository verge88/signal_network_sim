from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "5g"))

from run_sba_diagnosis import dependency_regressions, evaluate
from sba_diagnosis import (
    Incident, compare_dependency_probe, compare_overload_rules, compare_service_degradation, diagnose,
)
from sba_health import FaultFamily, OverloadBaseline, ProducerHealth
from sba_semantic_v3 import (
    AttackFamily, CompromiseMode, SemanticConfig, SemanticFact, SemanticQuorumDetector, SemanticSbaSimulator,
)


class DiagnosisTests(unittest.TestCase):
    def setUp(self):
        self.sim = SemanticSbaSimulator(seed=15, semantic_cfg=SemanticConfig(
            events_per_window_mean=16, evidence_miss_prob=0, false_evidence_prob=0))
        self.det = SemanticQuorumDetector()
        self.quiet = ProducerHealth(0, 0.3, 1, 0.1)
        self.window = self.sim.generate_window(0)
        self.producer = self.window.events[0].producer_id
        self.window.producer_health = {self.producer: self.quiet}

    def degrade(self):
        template = self.window.events[0]
        self.window.events = [
            replace(template, event_id=f"request-{i}", result="503") for i in range(3)
        ]
        # These requests have no semantic violations.
        self.window.observations = self.sim._observations(self.window.events, frozenset(), CompromiseMode.PASSIVE)

    def test_normal_and_single_operational_indicator(self):
        for health in (self.quiet, replace(self.quiet, restart_delta=1),
                       replace(self.quiet, cpu_fraction=0.99, queue_depth=24)):
            self.window.producer_health[self.producer] = health
            self.assertEqual(diagnose(self.det, self.window).incident, Incident.NORMAL)

    def test_same_client_failures_need_same_nf_evidence(self):
        self.degrade()
        for reading, expected in ((None, None), (self.quiet, None),
                                  (replace(self.quiet, restart_delta=1), FaultFamily.NF_RESTART),
                                  (replace(self.quiet, cpu_fraction=0.98, queue_depth=19),
                                   FaultFamily.NF_OVERLOAD)):
            self.window.producer_health = {"other": replace(self.quiet, restart_delta=2)}
            if reading is not None:
                self.window.producer_health[self.producer] = reading
            result = diagnose(self.det, self.window)
            self.assertEqual(result.incident, Incident.FAULT if expected else Incident.UNKNOWN)
            self.assertEqual(result.findings, ((self.producer, expected),) if expected else ())

    def test_discovery_alarm_depends_on_independent_registry_witness(self):
        window = self.sim.generate_window(1, attack_family=AttackFamily.DISCOVERY_POISON, hidden_calls=1)
        producer = window.events[-1].producer_id
        for reading, verdict in ((self.quiet, Incident.ATTACK),
                                 (replace(self.quiet, registry_lag_s=18), Incident.FAULT),
                                 (None, Incident.UNKNOWN)):
            window.producer_health = {producer: reading} if reading else {}
            result = diagnose(self.det, window)
            self.assertIn(SemanticFact.DISCOVERY, result.detection.fired_facts)
            self.assertEqual(result.incident, verdict)
            if verdict == Incident.FAULT:
                self.assertEqual(result.findings, ((producer, FaultFamily.NRF_REPLICA_LAG),))
            blind = replace(window, label=0, hidden_calls=0, attack_family=AttackFamily.NONE,
                            compromised_domains=frozenset(), fault_family=FaultFamily.NF_RESTART)
            self.assertEqual(diagnose(self.det, blind), result)

    def test_security_and_operational_evidence_coexist(self):
        window = self.sim.generate_window(2, attack_family=AttackFamily.NO_TOKEN, hidden_calls=4)
        for event in window.events:
            event.result = "503"
        window.producer_health = {event.producer_id: replace(self.quiet, restart_delta=1)
                                  for event in window.events}
        result = diagnose(self.det, window)
        self.assertEqual(result.incident, Incident.UNKNOWN)
        self.assertIn(SemanticFact.TOKEN, result.detection.fired_facts)
        self.assertTrue(result.findings)

    def test_no_witnesses_is_not_normal(self):
        self.window.observations = []
        self.assertEqual(diagnose(self.det, self.window).incident, Incident.UNKNOWN)

    def test_transport_only_is_undetermined(self):
        self.window.transport_residuals = {k: 10 for k in self.window.transport_residuals}
        self.det.global_transport_threshold = 1
        self.assertEqual(diagnose(self.det, self.window).incident, Incident.UNKNOWN)

    def test_skip_faults_in_benign_calibration(self):
        for fault in FaultFamily:
            if fault != FaultFamily.NONE:
                window = self.sim.generate_window(3, fault_family=fault)
                self.assertIsNotNone(window.producer_health)
                with self.assertRaises(ValueError):
                    self.det.fit([window])

    def test_legacy_defaults_and_optional_collection(self):
        observed = SemanticSbaSimulator(seed=21).generate_window(4, collect_health=True)
        legacy = SemanticSbaSimulator(seed=21).generate_window(4)
        self.assertIsNone(legacy.producer_health)
        self.assertEqual(observed.observations, legacy.observations)
        self.assertEqual(self.det.score(observed), self.det.score(legacy))

    def test_baselines_are_per_nf_and_replaced_on_refit(self):
        second = replace(self.quiet, cpu_fraction=0.68, queue_depth=5)
        first = replace(self.quiet, cpu_fraction=0.42, queue_depth=3)
        samples = [replace(self.window, producer_health={"a": first, "b": second}) for _ in range(100)]
        samples[0] = replace(samples[0], producer_health={"a": first, "b": second, "short": first})
        self.det.fit(samples)
        self.assertEqual(self.det.overload_baselines, {
            "a": OverloadBaseline(0.42, 3), "b": OverloadBaseline(0.68, 5)})
        self.det.fit([replace(self.window, producer_health=None)])
        self.assertEqual(self.det.overload_baselines, {})

    def test_relative_overload_needs_repeated_local_service_loss(self):
        self.degrade()
        self.det.overload_baselines = {self.producer: OverloadBaseline(0.75, 6)}
        self.window.producer_health[self.producer] = replace(self.quiet, cpu_fraction=0.80, queue_depth=7)
        fixed, current = compare_overload_rules(self.det, self.window)
        self.assertEqual(fixed.incident, Incident.UNKNOWN)
        self.assertEqual(current, diagnose(self.det, self.window))
        self.assertEqual(current.findings, ((self.producer, FaultFamily.NF_OVERLOAD),))
        self.assertEqual(current.incident, Incident.FAULT)

        # The same resource measurements with sparse or infrequent errors lack corroboration.
        successful = replace(self.window.events[0], result="200")
        self.window.events.extend(replace(successful, event_id=f"ok-{i}") for i in range(10))
        self.assertEqual(diagnose(self.det, self.window).incident, Incident.UNKNOWN)
        self.window.events = self.window.events[:2]
        self.assertEqual(diagnose(self.det, self.window).incident, Incident.UNKNOWN)

    def test_busy_healthy_nf_and_unrelated_nf_cannot_explain_503s(self):
        self.degrade()
        busy = replace(self.quiet, cpu_fraction=0.80, queue_depth=7)
        self.window.producer_health = {self.producer: busy}
        self.det.overload_baselines = {"other": OverloadBaseline(0.7, 5)}
        self.assertEqual(diagnose(self.det, self.window).incident, Incident.UNKNOWN)
        self.det.overload_baselines[self.producer] = OverloadBaseline(0.75, 7)
        self.assertEqual(diagnose(self.det, self.window).incident, Incident.UNKNOWN)
        self.det.overload_baselines[self.producer] = OverloadBaseline(0.75, 5)
        self.window.producer_health = {"other": busy}
        self.assertEqual(diagnose(self.det, self.window).incident, Incident.UNKNOWN)
        self.window.producer_health = {self.producer: busy}
        self.window.events = [replace(e, result="200") for e in self.window.events]
        self.assertEqual(diagnose(self.det, self.window).incident, Incident.NORMAL)

    def test_paired_report_accounts_for_all_windows(self):
        report = evaluate(22, [23], 1, 6, compare_fixed=True, normal_windows=3)
        rows = report["by_seed_and_family"]
        self.assertEqual(sum(r["n"] for r in rows), 14)
        for row in rows:
            self.assertEqual(sum(p["n"] for p in row["paired_decisions"]), row["n"])
            self.assertEqual(sum(row["predicted"].values()), row["n"])
            # Six calibration windows cannot enable the adaptive rule.
            self.assertTrue(all(p["fixed"] == p["calibrated"] for p in row["paired_decisions"]))

    def test_evaluation_seed_separation(self):
        for seeds in ([42], [91, 91], []):
            with self.assertRaises(ValueError):
                evaluate(42, seeds, 1, 12)

    def test_generic_service_errors_abstain_without_assigning_a_known_fault(self):
        self.degrade()
        self.window.producer_health[self.producer] = replace(
            self.quiet, cpu_fraction=0.98, queue_depth=24)
        for event, result in zip(self.window.events, ("500", "504", "timeout")):
            event.result = result
        previous, current = compare_service_degradation(self.det, self.window)
        self.assertEqual(previous.incident, Incident.NORMAL)
        self.assertEqual(current, diagnose(self.det, self.window))
        self.assertEqual(current.incident, Incident.UNKNOWN)
        self.assertEqual(current.reason, "unexplained_service_degradation")
        self.assertEqual(current.findings, ())

    def test_generic_degradation_requires_concentration_on_the_same_nf(self):
        self.degrade()
        for event in self.window.events:
            event.result = "502"
        template = self.window.events[0]
        self.window.events.extend(replace(template, event_id=f"ok-{i}", result="200")
                                  for i in range(9))
        self.assertEqual(diagnose(self.det, self.window).incident, Incident.UNKNOWN)
        self.window.events.append(replace(template, event_id="extra-ok", result="200"))
        self.assertEqual(diagnose(self.det, self.window).incident, Incident.NORMAL)
        for i in range(3):
            self.window.events[i].producer_id = f"distinct-{i}"
        self.assertEqual(diagnose(self.det, self.window).incident, Incident.NORMAL)

    def test_generic_errors_preserve_evidence_of_a_simultaneous_known_fault(self):
        self.degrade()
        self.window.producer_health[self.producer] = replace(self.quiet, restart_delta=1)
        template = self.window.events[0]
        self.window.events.extend(replace(template, event_id=f"timeout-{i}", result="timeout")
                                  for i in range(3))
        previous, current = compare_service_degradation(self.det, self.window)
        self.assertEqual(previous.incident, Incident.FAULT)
        self.assertEqual(current.incident, Incident.UNKNOWN)
        self.assertEqual(current.reason, "conflicting_evidence")
        self.assertEqual(current.findings, previous.findings)

    def test_dependency_outage_requires_local_probe_and_repeated_service_failures(self):
        self.degrade()
        for event, result in zip(self.window.events, ("503", "504", "timeout")):
            event.result = result
        failed = replace(self.quiet, dependency_probe_failed=True)
        self.window.producer_health["unrelated"] = failed
        self.assertNotEqual(diagnose(self.det, self.window).incident, Incident.FAULT)
        self.window.producer_health[self.producer] = failed
        previous, current = compare_dependency_probe(self.det, self.window)
        self.assertNotEqual(previous.incident, Incident.FAULT)
        self.assertEqual(current.incident, Incident.FAULT)
        self.assertEqual(current.findings, ((self.producer, FaultFamily.DEPENDENCY_OUTAGE),))
        self.assertIs(current.detection, previous.detection)
        template = self.window.events[0]
        self.window.events += [replace(template, event_id=f"ok-{i}", result="200") for i in range(10)]
        self.assertEqual(diagnose(self.det, self.window).findings, ())
        self.window.events = self.window.events[3:]
        self.assertEqual(diagnose(self.det, self.window).incident, Incident.NORMAL)

    def test_dependency_probe_does_not_explain_unrelated_server_errors(self):
        self.degrade()
        self.window.producer_health[self.producer] = replace(self.quiet, dependency_probe_failed=True)
        template = self.window.events[0]
        self.window.events += [replace(template, event_id=f"http500-{i}", result="500") for i in range(3)]
        result = diagnose(self.det, self.window)
        self.assertEqual(result.incident, Incident.UNKNOWN)
        self.assertEqual(result.reason, "conflicting_evidence")
        self.assertEqual(result.findings, ((self.producer, FaultFamily.DEPENDENCY_OUTAGE),))

    def test_already_explained_503s_do_not_corroborate_a_second_fault(self):
        self.degrade()
        self.window.producer_health[self.producer] = replace(
            self.quiet, restart_delta=1, dependency_probe_failed=True)
        previous, current = compare_dependency_probe(self.det, self.window)
        self.assertEqual(current, previous)
        self.assertEqual(current.incident, Incident.FAULT)
        self.assertEqual(current.findings, ((self.producer, FaultFamily.NF_RESTART),))

        # Additional, unexplained gateway failures can corroborate an overlapping outage.
        template = self.window.events[0]
        self.window.events += [replace(template, event_id=f"http504-{i}", result="504") for i in range(3)]
        result = diagnose(self.det, self.window)
        self.assertEqual(result.incident, Incident.UNKNOWN)
        self.assertEqual(result.findings, (
            (self.producer, FaultFamily.NF_RESTART), (self.producer, FaultFamily.DEPENDENCY_OUTAGE),
        ))

    def test_simultaneous_dependency_outage_preserves_token_quorum(self):
        window = self.sim.generate_window(2, attack_family=AttackFamily.NO_TOKEN, hidden_calls=1)
        template = window.events[-1]
        producer = template.producer_id
        window.events += [replace(template, event_id=f"failed-{i}", result="504") for i in range(6)]
        window.producer_health = {producer: replace(self.quiet, dependency_probe_failed=True)}
        result = diagnose(self.det, window)
        self.assertEqual(result.incident, Incident.UNKNOWN)
        self.assertIn(SemanticFact.TOKEN, result.detection.fired_facts)
        self.assertIn((producer, FaultFamily.DEPENDENCY_OUTAGE), result.findings)

    def test_dependency_regression_check_rejects_lost_attack(self):
        attack = Incident.ATTACK.value
        row = {"seed": 100, "family": "simulated", "truth": attack, "paired_decisions": [
            {"previous": attack, "current": Incident.UNKNOWN.value, "n": 1},
        ]}
        self.assertEqual(len(dependency_regressions({"by_seed_and_family": [row]})), 1)


if __name__ == "__main__":
    unittest.main()
