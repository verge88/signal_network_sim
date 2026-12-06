from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "5g"))

from sba_diagnosis import diagnose
from sba_health import ProducerHealth, FaultFamily
from sba_incident_v2 import assess, PathReading, SecurityState, OperationalState
from sba_semantic_v3 import (
    AttackFamily, CompromiseMode, SemanticConfig, SemanticFact, SemanticQuorumDetector,
    SemanticSbaSimulator, TrustDomain,
)


class JointResilienceTests(unittest.TestCase):
    def setUp(self):
        self.sim = SemanticSbaSimulator(seed=142, semantic_cfg=SemanticConfig(
            events_per_window_mean=30, evidence_miss_prob=0, false_evidence_prob=0))
        self.det = SemanticQuorumDetector()
        self.quiet = ProducerHealth(0, .3, 1, .1)

    def test_raw_detection_and_legacy_attribution_unchanged(self):
        for family in AttackFamily:
            w = self.sim.generate_window(1, attack_family=family, hidden_calls=3,
                collect_health=True)
            a = assess(self.det, w)
            self.assertEqual(a.legacy, diagnose(self.det, w))
            self.assertEqual(a.legacy.detection, self.det.score(w))
            self.assertFalse(a.raw_alert and not a.incident_alert)

    def test_mixed_security_and_restart(self):
        w = self.sim.generate_window(2, attack_family=AttackFamily.NO_TOKEN, hidden_calls=2)
        template = w.events[-1]
        w.events = [replace(template, event_id=f"e{i}", result="503") for i in range(4)]
        w.observations = self.sim._observations(w.events, frozenset(), CompromiseMode.PASSIVE)
        w.producer_health = {template.producer_id: replace(self.quiet, restart_delta=1)}
        r = assess(self.det, w)
        self.assertIn(SemanticFact.TOKEN, r.legacy.detection.fired_facts)
        self.assertEqual(r.security, SecurityState.INDICATOR)
        self.assertEqual(r.operational, OperationalState.CORROBORATED)
        self.assertEqual(r.state, "joint_security_and_fault_evidence")
        self.assertIn((template.producer_id, "nf_restart"), r.findings)
        blind = replace(w, label=0, attack_family=AttackFamily.NONE,
                        hidden_calls=0, fault_family=FaultFamily.NRF_REPLICA_LAG,
                        compromised_domains=frozenset({TrustDomain.SCP}))
        self.assertEqual(r, assess(self.det, blind))

    def test_path_impairment_requires_independent_same_path_support(self):
        w = self.sim.generate_window(3)
        template = w.events[0]
        w.events = [replace(template, event_id=f"e{i}", result="timeout") for i in range(4)]
        w.observations = self.sim._observations(w.events, frozenset(), CompromiseMode.PASSIVE)
        w.producer_health = {template.producer_id:self.quiet}
        path=(template.consumer_id,template.producer_id)
        evidence=PathReading(100, 50, 10, 5)
        for readings in ({}, {("other",path[1]):evidence}, {path:PathReading(100,50,10,0)}):
            self.assertEqual(assess(self.det,w,readings).operational, OperationalState.DEGRADED)
        r=assess(self.det,w,{path:evidence})
        self.assertEqual(r.operational, OperationalState.CORROBORATED)
        self.assertEqual(r.security, SecurityState.NONE)
        self.assertIn((path[1],"transport_path_impairment"),r.findings)
        w.events=[replace(e,result="200") for e in w.events]
        self.assertEqual(assess(self.det,w,{path:evidence}).operational,OperationalState.NONE)

    def test_missing_and_duplicate_witnesses_are_not_healthy_quorum(self):
        w=self.sim.generate_window(4, collect_health=True)
        w.observations=[];w.producer_health={};w.transport_residuals={}
        r=assess(self.det,w)
        self.assertEqual(r.state,"insufficient_coverage")
        self.assertFalse(r.coverage_sufficient)
        self.assertEqual(r.semantic_coverage,0)
        self.assertEqual(r.path_coverage,0)
        w=self.sim.generate_window(5,attack_family=AttackFamily.NO_TOKEN,hidden_calls=1)
        event=w.events[-1]
        vote=next(o for o in w.observations if o.event_id==event.event_id and o.fact==SemanticFact.TOKEN)
        w.observations=[vote]*5
        r=assess(self.det,w)
        self.assertTrue(r.raw_alert) # the preserved legacy channel is intentionally unchanged
        self.assertEqual(r.security,SecurityState.AMBIGUOUS)

    def test_registry_lag_does_not_prove_absence_of_attack(self):
        w=self.sim.generate_window(6,attack_family=AttackFamily.DISCOVERY_POISON,hidden_calls=1)
        producer=w.events[-1].producer_id
        w.producer_health={producer:replace(self.quiet,registry_lag_s=18)}
        r=assess(self.det,w)
        self.assertTrue(r.raw_alert)
        self.assertEqual(r.security,SecurityState.AMBIGUOUS)
        self.assertEqual(r.operational,OperationalState.CORROBORATED)
        self.assertEqual(r.state,"fault_supported_security_unresolved")


if __name__ == "__main__":
    unittest.main()
