from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from score_open5gs_adaptive_overload import OnlineAssessment,fit_contexts


def row(w=0,clients=8,tail=False,throttled=False):
    return dict(window=w,start_ts=6*w,end_ts=6*w+6,offered_clients=clients,
        nrf_http=[{"ok":True,"duration_s":.01}]*32+
                 [{"ok":True,"duration_s":.04 if tail else .01}]*8,
        udr_http=[{"ok":True,"duration_s":.01}]*5,
        nrf_cpu={"nr_periods":10,"nr_throttled":5 if throttled else 0,"throttled_usec":100000},
        mongo=[{"ok":True}]*4,udr_invocation_start="a",udr_invocation_end="a")


def model():
    return OnlineAssessment({"nrf":.05,"udr":.05},fit_contexts([row() for _ in range(40)]))


def test_tail_is_additional_same_window_evidence():
    m=model()
    r=m.assess(row(tail=True,throttled=True))
    assert not r["nrf_resource_overload"] and r["v8_resource_overload"]
    assert not r["persistent_resource_evidence"]
    assert m.assess(row(1,tail=True,throttled=True))["persistent_resource_evidence"]
    r=m.assess(row(2,throttled=True))
    assert r["persistent_resource_evidence"] and not r["v8_resource_overload"]
    assert r["v8_state"]=="persistent_resource_risk"
    assert not m.assess(row(3))["persistent_resource_evidence"]


def test_single_witness_and_missing_context():
    assert not model().assess(row(tail=True))["v8_resource_overload"]
    assert not model().assess(row(throttled=True))["v8_resource_overload"]
    r=model().assess(row(clients=4,tail=True,throttled=True))
    assert not r["v8_coverage"] and not r["v8_resource_overload"]
    assert r["security_state"]=="not_assessed"


def test_context_and_gap_reset():
    m=model()
    m.assess(row(tail=True,throttled=True))
    assert not m.assess(row(2,tail=True,throttled=True))["persistent_resource_evidence"]
    assert not m.assess(row(3,clients=4,throttled=True))["persistent_resource_evidence"]


def test_labels_irrelevant_and_legacy_kept():
    r=row(tail=True,throttled=True)
    assert model().assess(r)==model().assess(dict(r,phase="normal",fault="none"))
    r["nrf_http"]=[{"ok":False,"duration_s":.1}]*40
    out=model().assess(r)
    assert out["nrf_resource_overload"] and out["v8_resource_overload"]
    assert out["v8_dependency_fault"]==out["udr_dependency_fault"]
