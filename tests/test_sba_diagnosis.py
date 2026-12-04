from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "5g"))

from run_sba_diagnosis import evaluate
from sba_diagnosis import Incident, diagnose
from sba_health import FaultFamily, ProducerHealth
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

    def test_evaluation_seed_separation(self):
        for seeds in ([42], [91, 91], []):
            with self.assertRaises(ValueError):
                evaluate(42, seeds, 1, 12)


if __name__ == "__main__":
    unittest.main()
