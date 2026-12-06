from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "5g"))

from sba_incident_v2 import OperationalState, SecurityState, assess
from sba_runtime_fault import RuntimeReading, RUNTIME_FAULT
from sba_semantic_v3 import AttackFamily, CompromiseMode, SemanticConfig, SemanticQuorumDetector, SemanticSbaSimulator


class RuntimeFaultTests(unittest.TestCase):
    def setUp(self):
        sim = SemanticSbaSimulator(seed=71, semantic_cfg=SemanticConfig(
            events_per_window_mean=30, evidence_miss_prob=0, false_evidence_prob=0))
        self.sim = sim
        self.det = SemanticQuorumDetector()
        self.w = sim.generate_window(0, collect_health=True)
        self.nf = self.w.events[0].producer_id
        self.w.events = [replace(self.w.events[0], event_id=f"app-{i}", result="500")
                         for i in range(6)]
        self.w.observations = sim._observations(self.w.events, frozenset(), CompromiseMode.PASSIVE)
        self.good = RuntimeReading(40, 16)

    def test_requires_corroboration_same_nf(self):
        for evidence in ({}, {"other":self.good}, {self.nf:RuntimeReading(40, 1)},
                         {self.nf:RuntimeReading(0, 0)}, {self.nf:RuntimeReading(40, 41)}):
            r=assess(self.det,self.w,runtime_readings=evidence)
            self.assertNotIn((self.nf,RUNTIME_FAULT),r.findings)
            self.assertEqual(r.operational,OperationalState.DEGRADED)
        r=assess(self.det,self.w,runtime_readings={self.nf:self.good})
        self.assertIn((self.nf,RUNTIME_FAULT),r.findings)
        self.assertEqual(r.operational,OperationalState.CORROBORATED)
        self.assertEqual(r.security,SecurityState.NONE)
        self.w.events=[replace(e,result="200") for e in self.w.events]
        self.assertNotIn((self.nf,RUNTIME_FAULT),assess(
            self.det,self.w,runtime_readings={self.nf:self.good}).findings)

    def test_application_failure_does_not_mask_security(self):
        w=self.sim.generate_window(1, attack_family=AttackFamily.NO_TOKEN, hidden_calls=1, collect_health=True)
        e=w.events[-1]
        w.events=[replace(e,event_id=f"attack-app-{i}",result="500") for i in range(6)]
        w.observations=self.sim._observations(w.events,frozenset(),CompromiseMode.PASSIVE)
        r=assess(self.det,w,runtime_readings={e.producer_id:self.good})
        self.assertEqual(r.state,"joint_security_and_fault_evidence")
        self.assertTrue(r.raw_alert)
        self.assertIn((e.producer_id,RUNTIME_FAULT),r.findings)
        self.assertEqual(r.legacy.detection,self.det.score(w))


if __name__ == "__main__":
    unittest.main()
