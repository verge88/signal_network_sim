from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"5g"))
from sba_extended_health import Count, assess_extended
from sba_lifecycle_health import (LifecycleReading, assess_lifecycle, make_lifecycle_observer,
                                  make_application_observer)
from sba_runtime_fault import observe_runtime, RUNTIME_FAULT
from sba_health import FaultFamily
from sba_semantic_v3 import (AttackFamily, CompromiseMode, SemanticConfig,
    SemanticQuorumDetector, SemanticSbaSimulator, SemanticFact)


class LifecycleHealthTests(unittest.TestCase):
    def setUp(self):
        self.sim=SemanticSbaSimulator(seed=42,semantic_cfg=SemanticConfig(
            events_per_window_mean=30,evidence_miss_prob=0,false_evidence_prob=0))
        self.det=SemanticQuorumDetector()
        self.w=self.sim.generate_window(0)
        self.nf=self.w.events[0].producer_id
        self.high=Count(40,20)

    def set_events(self, status="200", discovery=False):
        e=self.w.events[0]
        self.w.events=[replace(e,event_id=f"x{i}",result=status,
            discovered_producer_id="old" if discovery else e.discovered_producer_id)
            for i in range(6)]
        self.w.observations=self.sim._observations(self.w.events,frozenset(),CompromiseMode.PASSIVE)

    def check_rule(self, family, full, partial):
        base=assess_extended(self.det,self.w)
        for readings in ({},{"other":full},{self.nf:partial}):
            self.assertNotIn((self.nf,family),assess_lifecycle(self.det,self.w,lifecycle=readings).findings)
        result=assess_lifecycle(self.det,self.w,lifecycle={self.nf:full})
        self.assertIn((self.nf,family),result.findings)
        self.assertEqual(result.legacy,base.legacy)
        self.assertEqual(result.security,base.security)
        self.assertTrue(set(base.findings).issubset(result.findings))

    def test_restart_requires_process_change_and_readiness(self):
        self.set_events("503")
        self.check_rule("nf_restart",LifecycleReading(True,self.high),LifecycleReading(True))
        self.set_events()
        self.assertNotIn((self.nf,"nf_restart"),assess_lifecycle(self.det,self.w,
            lifecycle={self.nf:LifecycleReading(True,self.high)}).findings)

    def test_registry_requires_quorum_and_two_sources(self):
        self.set_events(discovery=True)
        full=LifecycleReading(stale_versions=self.high,stale_discovery=self.high)
        self.check_rule("nrf_replica_lag",full,LifecycleReading(stale_versions=self.high))
        # Repeated votes of only one trust domain cannot manufacture a quorum.
        votes=[o for o in self.w.observations if o.fact==SemanticFact.DISCOVERY and o.inconsistent]
        self.assertTrue(votes)
        self.w.observations=[votes[0]]*10
        self.assertNotIn((self.nf,"nrf_replica_lag"),assess_lifecycle(self.det,self.w,
            lifecycle={self.nf:full}).findings)

    def test_application_requires_two_sources(self):
        self.set_events("500")
        self.check_rule(RUNTIME_FAULT,LifecycleReading(exception_traces=self.high,
            application_probe_errors=self.high),LifecycleReading(application_probe_errors=self.high))

    def test_runtime_observer_does_not_change_previous_world(self):
        a,b=SemanticSbaSimulator(seed=123),SemanticSbaSimulator(seed=123)
        for mode in ("background","application_failure","http500_only","runtime_only"):
            x=a.generate_window(1,collect_health=True)
            extra={}
            y=b.generate_window(1,collect_health=True,
                operational_observer=make_lifecycle_observer(np.random.default_rng(42),extra))
            r1=observe_runtime(x,a.producer_profiles,np.random.default_rng(8),np.random.default_rng(9),mode=mode)
            r2=observe_runtime(y,b.producer_profiles,np.random.default_rng(8),np.random.default_rng(9),mode=mode,
                observer=make_application_observer(np.random.default_rng(43),extra))
            self.assertEqual(x,y)
            self.assertEqual(r1,r2)

    def test_labels_do_not_change_assessment(self):
        self.set_events("503")
        reading={self.nf:LifecycleReading(True,self.high)}
        r=assess_lifecycle(self.det,self.w,lifecycle=reading)
        self.assertEqual(r,assess_lifecycle(self.det,replace(self.w,label=1,
            attack_family=AttackFamily.NO_TOKEN,fault_family=FaultFamily.NRF_REPLICA_LAG),lifecycle=reading))


if __name__=="__main__":
    unittest.main()
