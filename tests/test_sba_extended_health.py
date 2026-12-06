from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"5g"))
from sba_extended_health import Count, ExtendedReading, assess_extended, make_observer, confirmed_alarm
from sba_health import FaultFamily
from sba_incident_v2 import assess, SecurityState
from sba_semantic_v3 import AttackFamily, CompromiseMode, SemanticConfig, SemanticQuorumDetector, SemanticSbaSimulator


class ExtendedHealthTests(unittest.TestCase):
    def setUp(self):
        self.sim=SemanticSbaSimulator(seed=42,semantic_cfg=SemanticConfig(
            events_per_window_mean=30,evidence_miss_prob=0,false_evidence_prob=0))
        self.det=SemanticQuorumDetector()
        self.w=self.sim.generate_window(0)
        self.nf=self.w.events[0].producer_id
        self.high=Count(40,20)

    def errors(self, status):
        e=self.w.events[0]
        self.w.events=[replace(e,event_id=f"x{i}",result=status) for i in range(6)]
        self.w.observations=self.sim._observations(self.w.events,frozenset(),CompromiseMode.PASSIVE)

    def test_overload_requires_both_same_nf_witnesses(self):
        self.errors("503")
        both=ExtendedReading(self.high,self.high)
        for readings in ({},{"other":both},{self.nf:ExtendedReading(self.high,None)},
                         {self.nf:ExtendedReading(None,self.high)},
                         {self.nf:ExtendedReading(Count(0,0),self.high)}):
            self.assertNotIn((self.nf,"nf_overload"),assess_extended(self.det,self.w,extended=readings).findings)
        r=assess_extended(self.det,self.w,extended={self.nf:both})
        self.assertIn((self.nf,"nf_overload"),r.findings)
        self.assertTrue(confirmed_alarm(r))
        self.assertEqual(r.legacy,assess(self.det,self.w).legacy)

    def test_dependency_no_double_count_of_local_503(self):
        self.errors("503")
        both=ExtendedReading(self.high,self.high,self.high,self.high)
        r=assess_extended(self.det,self.w,extended={self.nf:both})
        self.assertIn((self.nf,"nf_overload"),r.findings)
        self.assertNotIn((self.nf,"dependency_outage"),r.findings)
        self.errors("504")
        r=assess_extended(self.det,self.w,extended={self.nf:both})
        self.assertIn((self.nf,"dependency_outage"),r.findings)
        self.assertNotIn((self.nf,"nf_overload"),r.findings)

    def test_missing_and_single_dependency_witness(self):
        self.errors("504")
        for reading in (ExtendedReading(dependency_rpc_failure=self.high),
                        ExtendedReading(active_probe_failure=self.high)):
            self.assertNotIn((self.nf,"dependency_outage"),
                assess_extended(self.det,self.w,extended={self.nf:reading}).findings)

    def test_observer_does_not_change_legacy_world(self):
        a,b=SemanticSbaSimulator(seed=234),SemanticSbaSimulator(seed=234)
        rng=np.random.default_rng(42)
        for fault in FaultFamily:
            reading={}
            x=a.generate_window(1,fault_family=fault,collect_health=True)
            y=b.generate_window(1,fault_family=fault,collect_health=True,
                operational_observer=make_observer(rng,"normal_indirect",reading))
            self.assertEqual(x,y)
            self.assertTrue(reading)

    def test_joint_attack_unchanged_and_labels_not_needed(self):
        w=self.sim.generate_window(2,attack_family=AttackFamily.NO_TOKEN,hidden_calls=1)
        e=w.events[-1];w.events=[replace(e,event_id=f"a{i}",result="504") for i in range(6)]
        w.observations=self.sim._observations(w.events,frozenset(),CompromiseMode.PASSIVE)
        readings={e.producer_id:ExtendedReading(dependency_rpc_failure=self.high,active_probe_failure=self.high)}
        r=assess_extended(self.det,w,extended=readings)
        self.assertEqual(r.security,SecurityState.INDICATOR)
        self.assertEqual(r.state,"joint_security_and_fault_evidence")
        self.assertEqual(r,assess_extended(self.det,replace(w,label=0,attack_family=AttackFamily.NONE,
            hidden_calls=0,fault_family=FaultFamily.NF_RESTART),extended=readings))


if __name__=="__main__":
    unittest.main()
